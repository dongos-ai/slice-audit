#!/usr/bin/env bash
# CPU only. REDUCE=1 includes source reduction. EXACT=1 repeats the draw-level verifier.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cache="${SLICE_CACHE:-$PWD/cache}"
base="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$base"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate replay directory.' >&2; exit 2 ;;
  esac
done
sha256sum -c docs/DECISIONS.sha256
data="$base/decision_inputs"
out="$base/decisions"
mkdir -p "$out" "$data"
if [[ "${REDUCE:-0}" == 1 ]]; then
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  python scripts/decision_inputs.py "$cache" --out "$data" "${flags[@]}"
  python scripts/compare_arrays.py results/decision_inputs "$data"
  for f in results/decision_inputs/*.csv; do cmp "$f" "$data/$(basename "$f")"; done
else
  cp results/decision_inputs/*.{npz,csv} "$data/"
fi
python -u scripts/decisions.py "$data" "$out" --workers "${WORKERS:-2}"
for f in results/decisions/*.{csv,json}; do cmp "$f" "$out/$(basename "$f")"; done
cmp <(gzip -dc results/decisions/offers.csv.gz) <(gzip -dc "$out/offers.csv.gz")
flags=()
if [[ "${EXACT:-0}" == 1 ]]; then flags=(--exact); fi
python -S verify_decisions.py "$base" "${flags[@]}"
python -S scripts/eleven_bits.py
python -S scripts/five_bits.py
python -S scripts/decision_miss.py "$base"
python -S scripts/drift.py "$base"
python -S scripts/decision_figure.py "$out"
cmp results/decisions/figure.svg "$out/figure.svg"
python scripts/feedback_view.py "$base/feedback.html"
cmp feedback.html "$base/feedback.html"
cmp results/feedback/figure.svg "$base/results/feedback/figure.svg"
echo "Reconciled the incumbent paths and decision-only controls."
