#!/usr/bin/env bash
# CPU-only transfer replay from the earlier fit and frozen test inputs.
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
sha256sum -c docs/ORDERING.sha256 docs/FITTED-ORDER.sha256 docs/RECORD.sha256
mkdir -p "$base"
run="$(mktemp -d "$base/ordering-XXXXXXXX")"
echo "Reconstruction in $run"
python -B -m scripts.fit_sequence results "$run/fitted-order.json"
cmp docs/fitted-order.json "$run/fitted-order.json"
if [[ "${REDUCE:-0}" == 1 ]]; then
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  python -B -m scripts.ordering_inputs "$cache" --out "$run/ordering_inputs" "${flags[@]}"
  python -B scripts/compare_arrays.py results/ordering_inputs "$run/ordering_inputs"
  for f in results/ordering_inputs/*.csv; do cmp "$f" "$run/ordering_inputs/$(basename "$f")"; done
else
  cp -r results/ordering_inputs "$run/ordering_inputs"
fi
python -B -m scripts.ordering_study "$run" "$run/ordering"
for f in results/ordering/*.json.gz; do
  cmp <(gzip -dc "$f") <(gzip -dc "$run/ordering/$(basename "$f")")
done
python -B -S verify_ordering.py --inputs "$run/ordering_inputs" --receipts "$run/ordering"
python -B -m scripts.restart_session "$run"
python -B -S -m scripts.ordering_view results "$run/ordering.html" --figure "$run/acquisition.svg"
cmp results/batches/figure.svg "$run/acquisition.svg"
cmp ordering.html "$run/ordering.html"
echo "Frozen orders, all receipts, restored sessions and interactive prices match."
