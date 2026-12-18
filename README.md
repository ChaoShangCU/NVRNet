<div align="center">

# NVRNet

**Fast single NV-center Ramsey characterization with a physics-informed neural network**

Denoise a few-sweep Ramsey trace of a single nitrogen-vacancy center, then read off its proximal ¹³C hyperfine
couplings, T₂\* and PL level.

[![arXiv](https://img.shields.io/badge/arXiv-2603.14144-b31b1b.svg)](https://arxiv.org/abs/2603.14144)
[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25395925.svg)](https://doi.org/10.5281/zenodo.25395925)
[![Data DOI](https://img.shields.io/badge/data-10.5281%2Fzenodo.25396132-1682D4.svg)](https://doi.org/10.5281/zenodo.25396132)
[![Weights](https://img.shields.io/badge/weights-GitHub%20Release-2ea44f.svg)](#data-and-weights)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![CPU or CUDA](https://img.shields.io/badge/inference-CPU%20%7C%20CUDA-76B900.svg)

[Overview](#overview) •
[Installation](#installation) •
[Quick start](#quick-start) •
[Results](#results) •
[Reproducing the paper](#reproducing-the-paper-figures) •
[Training](#training) •
[Data & weights](#data-and-weights) •
[Citation](#citation)

<img src="docs/img/fig1_workflow.png" width="460" alt="NVRNet workflow: experimental Ramsey acquisition, denoising module with uncertainty adapters, hyperfine predictor">

<sub><b>Workflow (Fig. 1).</b> A noisy few-sweep Ramsey trace and its uncertainty go through the denoiser (simulation-pretrained
core plus experimentally fine-tuned adapters). The hyperfine predictor then estimates the ¹³C count and the parallel couplings A∥.</sub>

</div>

---

## Overview

Single NV-center Ramsey measurements need long averaging before a conventional fit becomes reliable. NVRNet replaces
most of that averaging with networks pretrained on Hamiltonian-based spin-dynamics simulations with an experimentally
calibrated noise model:

| | Stage | What it does |
|:-:|---|---|
| 🧹 | **Denoiser core** | Two-stage UNet: a time–frequency stage on the real FFT, then an attention-augmented time-domain stage |
| 🔌 | **Uncertainty adapters** | Small front / back adapters fine-tuned on experimental traces while the core stays frozen (sim-to-real) |
| 🎛️ | **Auxiliary encoders** | Regress T₂\*, the PL / contrast level and the residual detuning f |
| 🧲 | **Hyperfine predictor** | Transformer over time, frequency and metadata tokens → ¹³C count (n ≤ 9) and \|A∥\| (50 kHz – 3 MHz) |

**Headline results (paper).** Across three NV centers, the fine-tuned denoiser lowers the median reconstruction error on
held-out few-sweep traces to **0.44–0.67×** the raw experimental noise level. Forward reconstructions from the inferred
hyperfine parameters reach normalized FFT reconstruction errors of **0.10–0.19**. Together this allows up to
**~40× faster** acquisition.

<details>
<summary><b>🏗️ Network architectures</b> (Figs. 3, 4, 6)</summary>
<br>

<p align="center"><img src="docs/img/fig3_denoiser_core.png" width="900" alt="Two-stage UNet denoiser core"></p>
<p align="center"><sub><b>Denoiser core (Fig. 3).</b> Stage 1 denoises the real and imaginary parts of the 101-bin real FFT and
returns to the time domain (IRFFT). Stage 2 refines in the time domain. Each UNet bottleneck is a multi-head
self-attention block.</sub></p>

<p align="center"><img src="docs/img/fig4_adapters.png" width="560" alt="Front and back uncertainty adapters around the frozen core"></p>
<p align="center"><sub><b>Uncertainty adapters (Fig. 4).</b> The front adapter takes the PL trace and its per-point uncertainty.
The back adapter maps the frozen core's output back to the experimental trace format. Only the adapters are trained on
experimental data.</sub></p>

<p align="center"><img src="docs/img/fig6_hf_predictor.png" width="820" alt="Transformer hyperfine predictor with auxiliary encoders"></p>
<p align="center"><sub><b>Hyperfine predictor (Fig. 6).</b> The auxiliary encoders (T₂\*, amplitude, detuning) give metadata tokens. These
are joined with 200 time tokens and 101 frequency tokens, and a 4-block Transformer predicts the ¹³C count and the
hyperfine values.</sub></p>

</details>

---

## Installation

```bash
git clone https://github.com/ChaoShangCU/NVRNet.git
cd NVRNet
conda env create -f environment.yml        # Python 3.12, numpy 1.26.4, scipy 1.17.1, matplotlib 3.11.2,
conda activate nvrnet                      # scikit-learn 1.9.1, pyyaml 6.0.3, torch 2.14.1 (versions pinned)
```

> [!NOTE]
> Inference runs on the **CPU or on any CUDA GPU** supported by PyTorch 2.14. The scripts use the GPU when one is
> available and fall back to the CPU otherwise; `--device cpu` forces the CPU. Training and the dataset-level evaluations
> are practical only on a GPU. For a smaller CPU-only install, see the comment at the top of `environment.yml`.

## Quick start

Run the full pipeline on 10 raw sweeps of NV 1, which are included in the repository:

```bash
bash scripts/download_weights.sh          # ~27 MB into weights/, SHA256 checked

# 10 raw sweeps averaged as in the paper; normalisation by the NV's reference fit (paper convention)
python inference/infer_trace.py --sweeps inference/example/sweeps --k 10 \
                                --reference inference/example/reference_fit.txt

# or an already averaged trace (CSV: tau_ns, PL_percent); without a reference the input itself sets the normalisation
python inference/infer_trace.py --trace inference/example/trace_K10.csv
```

Output in `inference/example/output/`:

| File | Contents |
|---|---|
| `result.json` | ¹³C count n with its class probabilities, \|A∥\| in kHz, T₂\* in µs, PL level, detuning, P(strong ¹³C) |
| `denoised.csv` | input, denoised trace and forward reconstruction |
| `trace.png` | the same in the time and frequency domain |

<details>
<summary><b>Input format and options</b></summary>
<br>

**Input format.** 200 points at τ = 0, 50, …, 9950 ns, PL in % (dark at τ = 0). Raw sweep files are the 4-column `.dat`
files of the experiment, with the −50 ns bright reference as the first row.

**Options:**
- `--adapters`: use the core + uncertainty adapters of Fig. 5 instead of the core alone. Needs `--sweeps`.
- `--f-center`: fringe centre used for the reconstruction. By default the detuning encoder sets it.
- `--f-art` and `--a-n`: measurement settings.
- `--device cpu|cuda`.

</details>

> [!IMPORTANT]
> **Normalisation.** The denoiser was trained on traces min-max normalised by the clean trace. In the paper, the min
> and max of each NV's fitted reference curve are used (`--reference`). Without a reference, `infer_trace.py` uses the
> min and max of the smoothed input. This variant was not used for the paper results.

---

## Results

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/img/fig5_denoising_exp.png" alt="Experimental denoising of NV 1-3">
<p><sub><b>Denoising on experimental data (Fig. 5).</b> (a–c) Noisy few-sweep inputs of NV 1–3, core-only and
core + adapter outputs, and the reference. (d) RMSE distributions. (e) RMSE against the number of averaged sweeps.</sub></p>
</td>
<td width="50%" valign="top">
<img src="docs/img/fig8_hf_exp.png" alt="Hyperfine prediction on NV 1-3">
<p><sub><b>Hyperfine inference on experimental data (Fig. 8).</b> (a–c) All-sweep average of NV 1–3 with the experimental
fit, the denoised few-sweep trace, and the forward reconstruction from the predicted ¹³C couplings. (d–f) The same as
FFT magnitudes.</sub></p>
</td>
</tr>
</table>

<p align="center"><img src="docs/img/fig7_hf_sim.png" width="760" alt="Hyperfine prediction on simulated test sets"></p>
<p align="center"><sub><b>Hyperfine prediction on simulated test sets (Fig. 7).</b> (a) Confusion matrix of the ¹³C
count. (b) Hyperfine MAE per count. (c) Error against the true |A∥|.</sub></p>

---

## Reproducing the paper figures

```bash
bash scripts/download_weights.sh
bash scripts/download_data.sh experiment results     # 47 MB + 38 MB from Zenodo
python figures/fig10_aux_exp.py                      # -> figures/out/auxiresexp_v3.{png,pdf}
```

| Figure | Script | Needs |
|---|---|---|
| Fig. 2: PCA, noise statistics | `figures/fig02_pca.py` | experiment, dataset `data_v2_5k` |
| Fig. 4: adapter schematic | `figures/fig04_adapters.py` | nothing (assets in `figures/assets/fig04/`) |
| Fig. 5: experimental denoising | `figures/fig05_denoising_exp.py` | experiment, weights (GPU recommended) |
| Fig. 7: hyperfine prediction, simulated test sets | `figures/fig07_hf_sim.py` | results (`eval/predictor_b50_ft`) |
| Fig. 8: hyperfine prediction on NV 1–3, Tables II and S | `figures/fig08_hf_exp.py` | experiment, results, weights |
| Fig. 9: auxiliary encoders, simulated test set | `figures/fig09_aux_sim.py` | results (`eval/aux_*`) |
| Fig. 10: T₂\* and PL on NV 1–3 | `figures/fig10_aux_exp.py` | experiment, results |
| Fig. 14: false-positive control | `figures/fig14_false_positive.py` | experiment, weights |
| Fig. 15: more NV 1–3 examples | `figures/fig15_hf_exp_more.py` | experiment, results, weights |
| refit3: uniform BIC refit of NV 1–3 | `figures/refit3.py` | experiment |

Every script states its figure number in its header. Figures and tables go to `figures/out/`. Figs. 1, 3 and 6 are
drawings and have no script.

<details>
<summary><b>Recomputing the intermediate results</b></summary>
<br>

The `results` download holds the intermediate files that the figures read. Each one can be recomputed:

```bash
python inference/run_experiments.py                                  # results/exp_pipeline_b50 (Fig. 8, 10, 15)
python figures/refit3.py                                             # results/refit3.json
python figures/fit_ref_t2.py --config figures/configs/ref_t2_refit.yaml
python figures/fit_ref_t2.py --config figures/configs/ref_t2_refit_fixedf.yaml
python training/evaluate_predictor.py --weights predictor --data data_v2_5k_fix --tag test_fix                         # Fig. 7
python training/evaluate_predictor.py --weights predictor --data data_v2_test_highn_b50 --train-data data_v2_5k_fix --tag test_highn_b50
python training/evaluate_aux.py --variant clean --data data_v2_5k                                                     # Fig. 9
```

The evaluations need the simulated datasets. Network outputs on the GPU are not bit-for-bit reproducible between runs
or machines (cuDNN / mixed-precision kernels). Medians and modal counts in `results/exp_pipeline_b50` agree to within
about 1 %, but individual traces can differ. Fig. 8 shows the single input with the lowest RMSE_FFT, so after a rerun it
can show a different example input than the paper. The released `results` reproduce the paper figures exactly.

`results/table_I_full.csv` (Table I) comes from the adapter run of the paper. `training/train_adapters.py` writes the
main columns of that table (`table_I.csv`).

</details>

<details>
<summary><b>Notes on Fig. 4 and fonts</b></summary>
<br>

Fig. 4 draws its labels and data thumbnails over a Blender render of the 3-D geometry. The render is shipped as an
image (`figures/assets/fig04/adapters_v2_raw.png`), together with its pixel anchors and legend icons; the Blender scene
itself is not part of this repository. To recompute the thumbnail trace (`figures/assets/fig04/trace.npz`) from the
experiment data and the released weights, run `python figures/fig04_export_trace.py`.

Fig. 4 uses Liberation Sans (Arial metrics, available in most Linux distributions). The other figures use Arial if
`fonts:` in `config/paths.yaml` points to it, and fall back to DejaVu Sans otherwise.

</details>

---

## Training

Each released network has a YAML file with its hyper-parameters in `training/configs/`. Options given on the command
line override the file.

```bash
# simulated datasets (or download them: scripts/download_data.sh data_v2_5k ...)
python simulation/generate_dataset.py --config simulation/configs/data_v2_5k.yaml
python simulation/relabel_band.py data_v2_5k data_v2_train_highn                    # 90 kHz -> 50 kHz label band
python simulation/check_dataset.py simulation/configs/data_v2_5k.yaml                # meta.json / configurations check

python training/train_core.py --config training/configs/core_randK.yaml              # denoiser core
python training/train_adapters.py --config training/configs/adapters_heldout.yaml    # adapters (needs the experiment data)
python training/denoise_shards.py --config training/configs/denoise_shards.yaml      # adds 'denoised' to data_v2_5k_fix
python training/train_aux.py --config training/configs/aux_t2.yaml                   # then aux_pl, aux_f, and the *_ft stages
python training/train_predictor.py --config training/configs/predictor_b50.yaml      # then _balanced, _ft
```

Checkpoints go to `checkpoints/<run>/` (`best.pt`, `last.pt`, `log.csv`). The fine-tuning stages read their starting
point from there (`init:` in the YAML). To use a trained checkpoint in place of a released weight file, pass the
checkpoint directory wherever a weight is expected (for example `--weights checkpoints/predictor_b50_ft`).

---

## Data and weights

### 🧠 Weights: GitHub Release `v1.0.0` (~27 MB)

`bash scripts/download_weights.sh` fetches them into `weights/` and checks their SHA256.

| File | Network |
|---|---|
| `denoiser_core_randK.pt` | denoiser core, simulation-pretrained (random K) |
| `adapters_heldout.pt` | uncertainty adapters, fine-tuned on the 7 training experiments (Fig. 5, 14) |
| `aux_t2_ft.pt`, `aux_pl_ft.pt`, `aux_f_ft.pt` | auxiliary encoders used by the pipeline (fine-tuned on clean + denoised traces) |
| `aux_t2.pt`, `aux_pl.pt`, `aux_f.pt` | auxiliary encoders before fine-tuning (Fig. 9) |
| `predictor_b50_ft.pt` | hyperfine predictor, label band 50 kHz – 3 MHz |
| `SHA256SUMS` | checksums |

### 📦 Data: Zenodo [`10.5281/zenodo.25396132`](https://doi.org/10.5281/zenodo.25396132) (17.3 GB in total)

`bash scripts/download_data.sh <item> [<item> ...]` (or `all`) fetches and unpacks each item.

| Item | Size | Contents |
|---|---:|---|
| `experiment` | 47 MB | raw single sweeps of the 10 Ramsey experiments, reference fits (train / test split of the adapters), Rabi scan, per-sweep normalised PL (noise-model fit) |
| `results` | 38 MB | experimental pipeline outputs, refits, Table I, evaluation outputs behind Figs. 7 and 9 |
| `data_v2_5k` | 5.4 GB | main simulated set (5000 train + 450 test configurations × 300 parameter draws) |
| `data_v2_5k_fix` | 6.7 GB | fine-tuning set (n = 0 allowed, A_N jitter) with the `denoised` field; its test split is the Fig. 7 main test set |
| `data_v2_train_highn` | 1.5 GB | count-balancing set (≥ 4 labelled ¹³C) |
| `data_v2_test_highn_b50` | 3.7 GB | high-count test set (Fig. 7, n ≥ 4) |

> [!NOTE]
> `data_v2_5k` and `data_v2_train_highn` are distributed with the 90 kHz label band they were generated with. Run
> `simulation/relabel_band.py data_v2_5k data_v2_train_highn` before training the predictor. `data_v2_5k_fix` is
> distributed already relabelled to 50 kHz (marked by its `relabel_b50.json`). `data_v2_test_highn_b50` was generated
> at 50 kHz.

---

## Repository layout

```
simulation/   closed-form Ramsey simulator (ramsey_fast.py), 13C hyperfine table (hyperfine_table.py, build_sites),
              noise model (noise_model.py + noise_model.json), dataset generator, 50 kHz relabelling, dataset checks,
              configs/ = one YAML per simulated dataset of the paper
models/       denoiser core (denoiser.py), uncertainty adapters (adapters.py), auxiliary encoders (aux_t2/aux_pl/aux_f.py,
              aux.py), hyperfine predictor (hyperfine_predictor.py), weight loading (loading.py)
training/     training / evaluation scripts; configs/ = hyper-parameters of every released network (YAML)
inference/    infer_trace.py (one trace -> denoised trace, n, |A∥|, T2*), run_experiments.py (pipeline over the 8 NVs),
              example/ (10 raw sweeps of NV 1 and its reference fit)
figures/      one script per paper figure (fig02 … fig15), the reference refits (fit_ref_t2.py, refit3.py),
              assets/fig04/ (rendered geometry and example trace of the Fig. 4 schematic)
scripts/      download_weights.sh, download_data.sh; maintainer scripts that build the release / Zenodo files
config/       paths.yaml (where data, weights and outputs live) and the shared command-line helpers
docs/img/     figures shown in this README
```

All paths are set in `config/paths.yaml` and are relative to the repository root by default (`data/`, `weights/`,
`results/`, `figures/out/`). To keep large files elsewhere, edit that file or point the environment variable
`NVRNET_PATHS` at a copy of it.

---

## Citation

If you use this code, please cite:

```bibtex
@misc{nvrnet2026,
  title         = {Fast Single Nitrogen-Vacancy Center Ramsey Characterization using a Physics-Informed Neural Network},
  author        = {Shang, Chao and Fuchs, Gregory D.},
  year          = {2026},
  eprint        = {2603.14144},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2603.14144}
}
```

To cite the software itself: [10.5281/zenodo.25395925](https://doi.org/10.5281/zenodo.25395925) (all versions;
v1.0.0 is [10.5281/zenodo.25395926](https://doi.org/10.5281/zenodo.25395926)).

See also [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
