#!/usr/bin/env bash
# Confirm new disclosure schedules against the original, measured control paths.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="${SLICE_OUT:-$PWD/rerun}"
case "$(realpath -m "$base")/" in
  "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate replay directory.' >&2; exit 2 ;;
esac
sha256sum -c docs/DECISIONS.sha256 docs/RESTARTS.sha256
if [[ "${REDUCE:-0}" == 1 ]]; then
  bash decisions.sh
else
  mkdir -p "$base/decision_inputs" "$base/decisions"
  cp results/decision_inputs/*.{csv,npz} "$base/decision_inputs/"
  cp results/decisions/{paths.csv,offers.csv.gz} "$base/decisions/"
fi
out="$base/restarts"
python scripts/restarts.py "$base/decision_inputs" "$base/decisions" "$out" --workers "${WORKERS:-2}"
for f in results/restarts/*.{csv,json}; do cmp "$f" "$out/$(basename "$f")"; done
cmp <(gzip -dc results/restarts/offers.csv.gz) <(gzip -dc "$out/offers.csv.gz")
flags=()
if [[ "${EXACT:-0}" == 1 ]]; then flags=(--exact); fi
python -S verify_restarts.py "$base" "${flags[@]}"
echo 'Reconciled all seven disclosure schedules and the three control paths.'
