# NVRNet

NVRNet denoises few-sweep Ramsey photoluminescence traces of a single nitrogen-vacancy (NV) center and estimates its
proximal ¹³C hyperfine couplings (count and |A∥|), T₂\* and PL level, using networks trained on physics-based simulations.

This repository contains the code for the paper *Fast Single Nitrogen-Vacancy Center Ramsey Characterization using a
Physics-Informed Neural Network* (see [Citation](#citation)): the Ramsey simulator and dataset generator, the model
definitions, the training and evaluation scripts with their configurations, end-to-end inference, and the scripts
that draw the paper figures. Network weights are attached to the GitHub Release. The experimental data, simulated
datasets and intermediate results are on Zenodo.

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
```

All paths are set in `config/paths.yaml` and are relative to the repository root by default
(`data/`, `weights/`, `results/`, `figures/out/`). To keep large files elsewhere, edit that file or point the
environment variable `NVRNET_PATHS` at a copy of it.

## Installation

```bash
git clone https://github.com/OWNER/NVRNet.git
cd NVRNet
conda env create -f environment.yml        # Python 3.12, numpy 1.26.4, scipy 1.17.1, matplotlib 3.11.2,
conda activate nvrnet                      # scikit-learn 1.9.1, pyyaml 6.0.3, torch 2.14.1 (versions pinned)
```

Inference runs on the CPU or on any CUDA GPU supported by PyTorch 2.14. The scripts use the GPU when one is available
and fall back to the CPU otherwise. `inference/infer_trace.py --device cpu` forces the CPU. Training and the
dataset-level evaluations are practical only on a GPU. For a smaller CPU-only install, see the comment at the top of
`environment.yml`.

## Quick start: inference on an example trace

```bash
bash scripts/download_weights.sh          # ~26 MB into weights/, SHA256 checked

# 10 raw sweeps of NV 1 averaged as in the paper; normalisation by the NV's reference fit (paper convention)
python inference/infer_trace.py --sweeps inference/example/sweeps --k 10 \
                                --reference inference/example/reference_fit.txt

# an already averaged trace (CSV: tau_ns, PL_percent); without a reference the input itself sets the normalisation
python inference/infer_trace.py --trace inference/example/trace_K10.csv
```

Output in `inference/example/output/`:
- `result.json`: 13C count n with its class probabilities, |A∥| in kHz, T₂\* in µs, PL level, detuning and P(strong 13C).
- `denoised.csv`: input, denoised trace and forward reconstruction.
- `trace.png`: the same in the time and frequency domain.

Input conventions: 200 points at τ = 0, 50, …, 9950 ns, PL in % (dark at τ = 0). Raw sweep files are the 4-column
`.dat` files of the experiment, with the −50 ns bright reference as the first row. Options:

- `--adapters`: use the core + uncertainty adapters of Fig. 5 instead of the core alone. Needs `--sweeps`.
- `--f-center`: fringe centre used for the reconstruction. By default the detuning encoder sets it.
- `--f-art` and `--a-n`: measurement settings.

**Normalisation.** The denoiser was trained on traces min-max normalised by the clean trace. In the paper, the min and
max of each NV's fitted reference curve are used (`--reference`). Without a reference, `infer_trace.py` uses the min
and max of the smoothed input. This variant was not used for the paper results.

## Reproducing the paper figures

Download the experimental data and the intermediate results, then run the figure scripts:

```bash
bash scripts/download_weights.sh
bash scripts/download_data.sh experiment results
python figures/fig10_aux_exp.py            # -> figures/out/auxiresexp_v3.{png,pdf}
```

| Figure | Script | Needs |
|---|---|---|
| Fig. 2 (PCA, noise statistics) | `figures/fig02_pca.py` | experiment, dataset `data_v2_5k` |
| Fig. 4 (adapter schematic) | `figures/fig04_adapters.py` | nothing (assets in `figures/assets/fig04/`) |
| Fig. 5 (experimental denoising) | `figures/fig05_denoising_exp.py` | experiment, weights (GPU recommended) |
| Fig. 7 (hyperfine prediction, simulated test sets) | `figures/fig07_hf_sim.py` | results (`eval/predictor_b50_ft`) |
| Fig. 8 (hyperfine prediction on NV 1–3) + Tables II, S | `figures/fig08_hf_exp.py` | experiment, results, weights |
| Fig. 9 (auxiliary encoders, simulated test set) | `figures/fig09_aux_sim.py` | results (`eval/aux_*`) |
| Fig. 10 (T₂\* and PL on NV 1–3) | `figures/fig10_aux_exp.py` | experiment, results |
| Fig. 14 (false-positive control) | `figures/fig14_false_positive.py` | experiment, weights |
| Fig. 15 (more NV 1–3 examples) | `figures/fig15_hf_exp_more.py` | experiment, results, weights |
| refit3 (uniform BIC refit of NV 1–3) | `figures/refit3.py` | experiment |

Every script states its figure number in its header. Figures and tables go to `figures/out/`.

Fig. 4 draws its labels and data thumbnails over a Blender render of the 3-D geometry, which is shipped as an image
(`figures/assets/fig04/adapters_v2_raw.png`, with its pixel anchors and legend icons); the Blender scene itself is not
part of this repository. The thumbnail trace (`figures/assets/fig04/trace.npz`) can be recomputed from the experiment
data and the released weights with `python figures/fig04_export_trace.py`. Fig. 4 uses Liberation Sans (Arial metrics,
in most Linux distributions); the other figures use Arial if `fonts:` in `config/paths.yaml` points to it.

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

## Data and weights

**Weights**: GitHub Release `v1.0.0`, fetched with `scripts/download_weights.sh` into `weights/`.

| File | Network |
|---|---|
| `denoiser_core_randK.pt` | denoiser core, simulation-pretrained (random K) |
| `adapters_heldout.pt` | uncertainty adapters, fine-tuned on the 7 training experiments (Fig. 5, 14) |
| `aux_t2_ft.pt`, `aux_pl_ft.pt`, `aux_f_ft.pt` | auxiliary encoders used by the pipeline (fine-tuned on clean + denoised traces) |
| `aux_t2.pt`, `aux_pl.pt`, `aux_f.pt` | auxiliary encoders before fine-tuning (Fig. 9) |
| `predictor_b50_ft.pt` | hyperfine predictor, label band 50 kHz – 3 MHz |
| `SHA256SUMS` | checksums |

**Data**: Zenodo record DOI `10.5281/zenodo.TODO`, fetched with `scripts/download_data.sh <item>`.

| Item | Contents |
|---|---|
| `experiment` | raw single sweeps of the 10 Ramsey experiments, reference fits (train / test split of the adapters), Rabi scan, per-sweep normalised PL (noise-model fit) |
| `results` | experimental pipeline outputs, refits, Table I, evaluation outputs behind Fig. 7 and 9 |
| `data_v2_5k` | main simulated set (5000 train + 450 test configurations × 300 parameter draws) |
| `data_v2_5k_fix` | fine-tuning set (n = 0 allowed, A_N jitter) with the `denoised` field; its test split is the Fig. 7 main test set |
| `data_v2_train_highn` | count-balancing set (≥ 4 labelled ¹³C) |
| `data_v2_test_highn_b50` | high-count test set (Fig. 7, n ≥ 4) |

`data_v2_5k` and `data_v2_train_highn` are distributed with the 90 kHz label band they were generated with. Run
`simulation/relabel_band.py data_v2_5k data_v2_train_highn` before training the predictor. `data_v2_5k_fix` is
distributed already relabelled to 50 kHz (marked by its `relabel_b50.json`); `data_v2_test_highn_b50` was generated at
50 kHz.

## Citation

If you use this code, please cite:

```bibtex
@article{nvrnet2026,
  title   = {Fast Single Nitrogen-Vacancy Center Ramsey Characterization using a Physics-Informed Neural Network},
  author  = {TODO},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```

See also `CITATION.cff`.

## License

MIT, see `LICENSE`.
