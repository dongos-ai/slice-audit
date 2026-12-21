#!/usr/bin/env bash
# Default is offline audit replay. Set INFER=1 to generate actual local likelihoods.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cache="${SLICE_CACHE:-$PWD/cache}"
root="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$root"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo "Choose a separate cache and output folder" >&2; exit 2 ;;
  esac
done
sha256sum -c docs/CHECKPOINTS.sha256 docs/WEIGHTS.sha256 docs/CORRECTED.sha256
src=results/arc
out="$root/arc"
mkdir -p "$out"
if [[ "${INFER:-0}" == 1 ]]; then
  if [[ -f "$out/bench-143000.csv" && "${RETIME:-0}" != 1 ]]; then
    echo "Existing timing table in the new inference directory. Choose a fresh SLICE_OUT." >&2
    exit 2
  fi
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  if [[ "${STAGED:-0}" != 1 ]]; then
    CUDA_VISIBLE_DEVICES="" python -u scripts/weights.py "$cache" "${flags[@]}"
  fi
  for step in 100000 120000 138000 139000 140000 141000 142000 143000; do
    python -u scripts/arc.py "$cache" "$out" "$step" "${flags[@]}"
  done
  python scripts/compare_arrays.py results/arc "$out"
  src="$out"
  if [[ "${RETIME:-0}" == 1 ]]; then
    python -u scripts/arc.py "$cache" "$out" 143000 --benchmark --offline
  fi
fi
checks=()
if [[ "${INFER:-0}" != 1 || "${RETIME:-0}" == 1 ]]; then checks+=(--require-bench); fi
python scripts/arc_report.py "$src" "$out" --timing "${checks[@]}"
if [[ "${INFER:-0}" != 1 ]]; then
  cmp results/arc/timing.csv "$out/timing.csv"
  cmp results/arc/census.csv "$out/census.csv"
fi
for f in summary.json trials.csv comparisons.csv; do
  cmp "results/arc/$f" "$out/$f"
done
echo "Reconciled all seven Pythia transitions."
