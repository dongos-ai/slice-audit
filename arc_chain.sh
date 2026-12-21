#!/usr/bin/env bash
# Replay every request from the one-model timing study without loading weights.
# INFER=1 explicitly requests nine serial GPU runs against verified local files.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cache="${SLICE_CACHE:-$PWD/cache}"
root="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$root"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo "Select a separate replay directory." >&2; exit 2 ;;
  esac
done
sha256sum -c docs/CHECKPOINTS.sha256 docs/WEIGHTS.sha256 docs/CORRECTED.sha256 docs/ARC-CHAIN.sha256 docs/ARC-RESTART.sha256
src=results/arc-chain
data=results/arc
out="$root/arc-chain"
if [[ "${INFER:-0}" == 1 ]]; then
  data="${CENSUS:-$root/arc}"
  src="$out"
  if [[ -e "$out/runs" ]]; then
    echo "Select an empty output directory for timed results." >&2
    exit 2
  fi
  python scripts/compare_arrays.py results/arc "$data"
  policies=(census fresh shared)
  for rep in 0 1 2; do
    for pos in 0 1 2; do
      arm="${policies[$(((rep+pos)%3))]}"
      python -u scripts/arc_chain.py "$cache" "$data" "$out" --rep "$rep" --arm "$arm"
    done
  done
fi
python scripts/arc_chain.py "$cache" "$data" "$out" --runs "$src"
cmp results/arc-chain/work.csv "$out/work.csv"
python scripts/arc_view.py "$data" "$src" "$root/arc.html" --figure-output "$out/figure.svg"
if [[ "${INFER:-0}" != 1 ]]; then
  cmp results/arc-chain/summary.json "$out/summary.json"
  cmp results/arc-chain/timings.csv "$out/timings.csv"
  cmp results/arc-chain/figure.svg "$out/figure.svg"
  cmp arc.html "$root/arc.html"
fi
echo "Reconciled the complete live request transcripts."
