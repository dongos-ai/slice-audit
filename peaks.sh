#!/usr/bin/env bash
# Recompute the deterministic high-water mark and verify the lower certificates.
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
sha256sum -c docs/DECISIONS.sha256 docs/PEAKS.sha256 docs/RECORD.sha256 docs/RESIDENCY.sha256
mkdir -p "$base"
out="$(mktemp -d "$base/peaks-XXXXXXXX")"
echo "Replaying in $out"
for panel in development additional; do
  inputs="decision_inputs"
  if [[ "$panel" == additional ]]; then inputs="peak_inputs"; fi
  data="$out/$inputs"
  mkdir -p "$data"
  if [[ "${REDUCE:-0}" == 1 ]]; then
    flags=()
    if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
    python "scripts/$inputs.py" "$cache" --out "$data" "${flags[@]}"
    python scripts/compare_arrays.py "results/$inputs" "$data"
    for f in results/"$inputs"/*.csv; do cmp "$f" "$data/$(basename "$f")"; done
  else
    cp results/"$inputs"/*.{npz,csv} "$data/"
  fi
  python -u scripts/peak_study.py "$data" "$out/peaks/$panel" --workers "${WORKERS:-2}"
  python -u scripts/record_study.py "$data" "$out/record/$panel" --workers "${WORKERS:-2}"
  for method in peaks record; do
    for f in results/"$method"/"$panel"/*.json.gz; do
      cmp <(gzip -dc "$f") <(gzip -dc "$out/$method/$panel/$(basename "$f")")
    done
  done
done
python -S verify_peaks.py "$out" --exact
python -S scripts/peak_receipt.py export "$out/minimum.json" --results "$out"
python -S scripts/peak_receipt.py check "$out/minimum.json"
python -S scripts/record_prices.py "$out"
python -B -m scripts.resident_study "$out" "$out/record/residency.json.gz"
cmp <(gzip -dc "$out/record/residency.json.gz") <(gzip -dc results/record/residency.json.gz)
python -B -S verify_residency.py "$out"
python -S scripts/peak_view.py "$out" "$out/peaks.html"
cmp peaks.html "$out/peaks.html"
echo "All peak decisions, minimum certificates and ordered audit bills match."
