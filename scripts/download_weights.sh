#!/usr/bin/env bash
# Download the network weights (GitHub Release assets) into weights/ and check their SHA256 sums.
#   bash scripts/download_weights.sh
# NVRNET_WEIGHTS_URL overrides the source (any URL curl understands, e.g. a mirror or file:///path/to/assets).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${NVRNET_WEIGHTS_URL:-https://github.com/OWNER/NVRNet/releases/download/v1.0.0}"   # TODO: fill in OWNER / tag at release
FILES="denoiser_core_randK.pt adapters_heldout.pt aux_t2_ft.pt aux_pl_ft.pt aux_f_ft.pt aux_t2.pt aux_pl.pt aux_f.pt predictor_b50_ft.pt SHA256SUMS"
mkdir -p weights
for f in $FILES; do
  echo "-> weights/$f"; curl -fL --retry 3 -o "weights/$f" "$BASE/$f"
done
(cd weights && sha256sum -c SHA256SUMS)
