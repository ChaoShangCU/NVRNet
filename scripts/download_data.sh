#!/usr/bin/env bash
# Download data from Zenodo and unpack it into data/ and results/ (paths of config/paths.yaml defaults).
#   bash scripts/download_data.sh experiment            # raw experimental sweeps + reference fits (~20 MB): inference, Fig. 5, 8, 10, 14, 15
#   bash scripts/download_data.sh results               # intermediate results (pipeline outputs, evaluations, refits): Fig. 7-10, 15 without a GPU
#   bash scripts/download_data.sh data_v2_5k ...        # simulated datasets (see README, "Data"); several GB each
#   bash scripts/download_data.sh all
# NVRNET_DATA_URL overrides the source (e.g. file:///path/to/zenodo_upload).
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${NVRNET_DATA_URL:-https://zenodo.org/records/RECORD_ID/files}"                   # TODO: fill in the Zenodo record id
SETS="experiment results data_v2_5k data_v2_5k_fix data_v2_train_highn data_v2_test_highn_b50"
[ $# -eq 0 ] && { echo "usage: $0 experiment|results|<dataset>|all ..."; echo "datasets: $SETS"; exit 2; }
[ "$1" = all ] && set -- $SETS
mkdir -p data
fetch() { curl -fL --retry 3 -o "$2" "$BASE/$1" || curl -fL --retry 3 -o "$2" "$BASE/$1?download=1"; }
fetch SHA256SUMS data/SHA256SUMS.zenodo
for s in "$@"; do
  f="nvrnet_$s.tar"; echo "-> $f"; fetch "$f" "data/$f"
  (cd data && grep " $f\$" SHA256SUMS.zenodo | sha256sum -c -)
  case "$s" in
    results) tar -xf "data/$f" -C . ;;                  # -> results/
    *)       tar -xf "data/$f" -C data ;;               # -> data/experiment/, data/<dataset>/
  esac
  rm "data/$f"
done
