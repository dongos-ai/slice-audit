#!/usr/bin/env bash
# CPU only. Use REDUCE=1 to regenerate the 208 histories from the pinned archives.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cache="${SLICE_CACHE:-$PWD/cache}"
base="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$base"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo 'Select separate cache and run directories.' >&2; exit 2 ;;
  esac
done
sha256sum -c docs/SHIFT.sha256 docs/CENSORED.sha256 docs/FITTED-ORDER.sha256 docs/BATCHES.sha256
mkdir -p "$base"
run="$(mktemp -d "$base/shift-XXXXXXXX")"
echo "Reconstruction in $run"
inputs="$PWD/results/shift_inputs"
if [[ "${REDUCE:-0}" == 1 ]]; then
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  inputs="$run/shift_inputs"
  python -B -m scripts.shift_inputs "$cache" "$inputs" --workers "${WORKERS:-1}" "${flags[@]}"
  python -B scripts/compare_arrays.py results/shift_inputs "$inputs"
  for f in results/shift_inputs/*.csv results/shift_inputs/singletons.json; do
    cmp "$f" "$inputs/$(basename "$f")"
  done
fi
python -B -m scripts.shift_study "$inputs" "$run/shift"
for f in results/shift/*.json.gz; do
  cmp <(gzip -dc "$f") <(gzip -dc "$run/shift/$(basename "$f")")
done
python -B -S verify_shift.py --inputs "$inputs" --receipts "$run/shift" --json >"$run/shift.json"
cmp results/shift.json "$run/shift.json"
python -B -S -m scripts.shift_view "$run/shift.json" "$run/shift" "$run/shift.html" "$run/shift.svg"
cmp shift.html "$run/shift.html"
cmp results/shift.svg "$run/shift.svg"
echo 'All smaller-model histories, five policies, hindsight prices and paired summaries match.'
