# Hyperfine predictor: Transformer encoder over time / frequency / metadata tokens -> 13C count + |A_par| couplings.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LightweightC13Encoder(nn.Module):
    """
    Tiny Transformer encoder for C-13 count + hyperfine (Cij) prediction.

    Tokens per sample (L=200 -> F=101):
      [CLS] [PL] [T2] TIME_1..TIME_200 FREQ_1..FREQ_101  => Ttot = 304

    Inputs:
      clean    : [B,1,L]    (clean trace)
      time     : [B,L] or None (unused here)
      pl_gt    : [B] or None (PL%; if None -> error)
      t2_ns_gt : [B] or None (T2* ns; if None -> error)

    Outputs (dict):
      'count_logits' : [B,11]    (0..10)
      'cij_pred'     : [B,10]    (kHz)
      'pl_used'      : [B]
      't2_used'      : [B]
    """

    def __init__(self,
                 L: int = 200,
                 d_model: int = 256,
                 nhead: int = 8,
                 depth: int = 4,
                 dim_ff: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.L = int(L)
        self.F = self.L // 2 + 1   # 200 -> 101
        self.Ttot = 1 + 2 + self.L + self.F

        # Scalar -> token embeddings
        self.proj_time = nn.Linear(1, d_model)
        self.proj_freq = nn.Linear(1, d_model)
        self.proj_meta = nn.Linear(1, d_model)
        self.cls_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_embed, std=0.02)

        # Token type embeddings: 0=CLS,1=PL,2=T2,3=TIME,4=FREQ
        self.type_embed = nn.Embedding(5, d_model)

        # Learned positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.Ttot, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        # Transformer encoder (batch_first)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        # Heads from [CLS]
        self.count_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 11))
        self.cij_head   = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 10))

    # -------- helpers --------
    @staticmethod
    def _norm_per_trace(x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        s = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (x - m) / s

    @staticmethod
    def _rfft_logmag(x: torch.Tensor) -> torch.Tensor:
        X = torch.fft.rfft(x.squeeze(1), dim=-1)   # [B, F]
        mag = torch.abs(X)
        return torch.log1p(mag).unsqueeze(-1)      # [B, F, 1]

    @staticmethod
    def _scale_pl(pl: torch.Tensor) -> torch.Tensor:
        # PL is roughly 50..100 (%)
        return pl.float() / 100.0

    @staticmethod
    def _scale_t2_ns(t2_ns: torch.Tensor) -> torch.Tensor:
        # 500..10000 ns -> ~6.22..9.21
        return torch.log1p(t2_ns.float())

    # -------- forward --------
    def forward(self, clean: torch.Tensor,
                time: torch.Tensor | None = None,
                pl_gt: torch.Tensor | None = None,
                t2_ns_gt: torch.Tensor | None = None):
        """
        clean: [B,1,L]
        """
        B, C, L = clean.shape
        assert C == 1 and L == self.L, f"Expected [B,1,{self.L}], got {clean.shape}"
        if pl_gt is None or t2_ns_gt is None:
            raise ValueError("This lightweight model expects pl_gt and t2_ns_gt (use your meta labels).")

        # Numeric tokens
        clean_n = self._norm_per_trace(clean)                 # [B,1,L]
        time_tok = clean_n.transpose(1, 2)                    # [B,L,1]
        freq_tok = self._rfft_logmag(clean_n)                 # [B,F,1]

        time_emb = self.proj_time(time_tok)                   # [B,L,D]
        freq_emb = self.proj_freq(freq_tok)                   # [B,F,D]

        # Meta tokens
        pl_used = pl_gt.view(B)
        t2_used = t2_ns_gt.view(B)

        pl_emb = self.proj_meta(self._scale_pl(pl_used).view(B,1,1))    # [B,1,D]
        t2_emb = self.proj_meta(self._scale_t2_ns(t2_used).view(B,1,1)) # [B,1,D]
        cls_emb = self.cls_embed.expand(B, -1, -1)                      # [B,1,D]

        # Concat sequence
        x = torch.cat([cls_emb, pl_emb, t2_emb, time_emb, freq_emb], dim=1)  # [B,Ttot,D]

        # Add token-type embeddings
        type_ids = torch.cat([
            torch.zeros(B,1, dtype=torch.long, device=x.device),                     # CLS=0
            torch.ones(B,1, dtype=torch.long, device=x.device),                      # PL=1
            torch.full((B,1), 2, dtype=torch.long, device=x.device),                 # T2=2
            torch.full((B,self.L), 3, dtype=torch.long, device=x.device),            # TIME=3
            torch.full((B,self.F), 4, dtype=torch.long, device=x.device),            # FREQ=4
        ], dim=1)  # [B,Ttot]
        x = x + self.type_embed(type_ids)

        # Add positional embeddings
        x = x + self.pos_embed[:, :x.size(1), :]

        # Encode
        h = self.encoder(x)                            # [B,Ttot,D]
        cls = h[:, 0, :]                               # [B,D]

        # Heads
        count_logits = self.count_head(cls)            # [B,11]
        cij_pred     = self.cij_head(cls)              # [B,10]

        return {"count_logits": count_logits, "cij_pred": cij_pred,
                "pl_used": pl_used, "t2_used": t2_used}



# v2 (all released weights): + one head on the [CLS] token, 'strong_logit' [B] = logit that the NV has a 13C with |A|
# above the regression band (families A-F). Tokens, embeddings and the count / Cij heads are unchanged.
class LightweightC13EncoderV2(LightweightC13Encoder):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        d = self.cls_embed.shape[-1]
        self.strong_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self._cls = None
        self.count_head.register_forward_hook(lambda m, inp, out: setattr(self, "_cls", inp[0]))

    def forward(self, clean, time=None, pl_gt=None, t2_ns_gt=None):
        out = super().forward(clean, time=time, pl_gt=pl_gt, t2_ns_gt=t2_ns_gt)
        out["strong_logit"] = self.strong_head(self._cls).squeeze(-1)
        return out
