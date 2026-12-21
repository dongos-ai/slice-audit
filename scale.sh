#!/usr/bin/env bash
# Default to CPU replay of the 45 deposited trials. Repeated calls keep every CSV.
# INFER=1 needs an offline cache and a new SLICE_OUT for the live measurements.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUTF8=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

fail() { printf '%s\n' "$*" >&2; exit 2; }
infer="${INFER:-0}"
[[ "$infer" == 0 || "$infer" == 1 ]] || fail "INFER must be 0 or 1."
cache="$(realpath -m -- "${SLICE_CACHE:-$PWD/cache}")"
dest="${SLICE_OUT:-$PWD/rerun}"
root="$(realpath -m -- "$dest")"
for path in "$cache" "$root"; do
  case "$path/" in
    "$(realpath results)/"*|"$(realpath .)/") fail "Choose paths outside the archived results." ;;
  esac
done
if [[ "$root/" == "$cache/"* || "$cache/" == "$root/"* || "$root/" == "$(realpath -m cache)/"* ]]; then
  fail "Keep the scale output and model cache separate."
fi
if [[ "$infer" == 1 && ( -e "$root" || -L "$dest" ) ]]; then
  fail "Choose a new SLICE_OUT directory for live scale timings."
fi
sha256sum -c docs/CHECKPOINTS.sha256 docs/WEIGHTS.sha256 docs/CORRECTED.sha256 docs/ARC-RESTART.sha256 docs/SCALE.sha256 docs/SCALE-CACHE.sha256
evidence=results
out="$root/scale"
if [[ "$infer" == 1 ]]; then
  # Catch a missing ARC census or incompatible environment before timing five models.
  python - <<'PY'
import lm_eval
import torch
import transformers
from verify_scale import ROOT, calibration

meta = calibration(ROOT / "arc")[-1]
actual = (torch.cuda.get_device_name(), torch.__version__, transformers.__version__, lm_eval.__version__)
expected = tuple(meta[key] for key in ("device", "torch", "transformers", "lm_eval"))
if actual != expected:
    raise SystemExit(f"Incumbent environment {expected} differs from {actual}")
PY
  python scripts/artifacts.py "$cache" ARC-Challenge/test ARC-Easy/test --offline
  python scripts/scale_weights.py "$cache" --offline
  mkdir -p -- "$(dirname "$root")"
  mkdir -- "$root"
  mkdir -- "$out"
  cp -R -- results/arc "$root/arc"
  evidence="$root"
  for size in 70m 160m 410m 1b 1.4b; do
    python -u scripts/scale.py live "$cache" "$evidence/arc" "$out" "$size" 2>&1 | tee "$out/$size.log" || {
      status=$?
      printf 'Trial process failed with status %s\n' "$status" >> "$out/$size.log"
      exit "$status"
    }
  done
else
  mkdir -p -- "$root"
  if [[ -e "$out" || -L "$out" ]]; then
    out="$(mktemp -d -- "$root/scale-replay-XXXXXXXX")"
  else
    mkdir -- "$out"
  fi
fi
printf 'Writing the new screen to %s\n' "$out/screens.csv"
python scripts/scale.py replay "$evidence/arc" "$evidence/scale" "$out/screens.csv"
python -S verify_scale.py "$evidence" --exact
python -S scripts/scale_pairing.py "$evidence"
if [[ "$infer" == 1 ]]; then
  python -S scripts/scale_compare.py results "$evidence"
else
  cmp -- results/scale/screens.csv "$out/screens.csv"
fi
python -S scripts/scale_view.py "$evidence" "$out/scale.html"
if [[ "$infer" == 0 ]]; then cmp -- scale.html "$out/scale.html"; fi
echo "Reconciled replacement decisions and their charged questions."
