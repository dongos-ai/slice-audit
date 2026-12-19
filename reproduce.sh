#!/usr/bin/env bash
# Default: regenerate the primary and robustness studies, excluding variable timings.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cache="${SLICE_CACHE:-$PWD/cache}"
dest="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$dest"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*) echo "Choose a directory outside the archive" >&2; exit 2 ;;
  esac
done
sha256sum -c docs/PROTOCOL.sha256 docs/TRANSFER.sha256 docs/FOLLOWUP.sha256
python -m unittest discover -s tests -v
mkdir -p "$dest"
profile=full
if [[ "${OFFLINE:-0}" == 1 ]]; then
  profile=panels
  panel=results/panel.npz
  parents=results/parents.npz
else
  mkdir -p "$cache"
  python -u scripts/pilot.py "$cache"
  python scripts/screen.py "$cache" "$dest/pilot.csv"
  python -u scripts/train.py "$cache" "$dest"
  python -u scripts/parents.py "$cache" "$dest"
  python -u scripts/transfer.py "$cache" "$dest"
  panel="$dest/panel.npz"
  parents="$dest/parents.npz"
fi
python -u replay.py --panel "$panel" --out "$dest"
python scripts/check_risk.py "$dest"
python scripts/inspect_miss.py "$panel" "$dest"
python -u scripts/followup.py "$dest" --panel "$panel" --parents "$parents"
python scripts/figure.py "$dest"
python scripts/compare.py results "$dest" --profile "$profile"
python scripts/build_demo.py "$dest" "$dest/index.html"
cmp index.html "$dest/index.html"
if [[ "$profile" == full && "${RUN_BENCHMARK:-0}" == 1 ]]; then
  python -u scripts/benchmark.py "$cache" "$dest"
fi
