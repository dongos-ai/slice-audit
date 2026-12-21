#!/usr/bin/env bash
# Reprice five-bit reports and reconcile both limiting policies.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="${SLICE_OUT:-$PWD/rerun}"
case "$(realpath -m "$base")/" in
  "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate replay directory.' >&2; exit 2 ;;
esac
sha256sum -c docs/DECISIONS.sha256 docs/LEAST.sha256
if [[ "${REDUCE:-0}" == 1 ]]; then
  bash decisions.sh
else
  mkdir -p "$base/decision_inputs" "$base/decisions"
  cp results/decision_inputs/*.{csv,npz} "$base/decision_inputs/"
  cp results/decisions/{paths.csv,offers.csv.gz} "$base/decisions/"
fi
out="$base/least"
python -S scripts/least_bound.py
python scripts/least_study.py "$base/decision_inputs" "$base/decisions" "$out" --workers "${WORKERS:-2}"
for f in results/least/*.{csv,json}; do cmp "$f" "$out/$(basename "$f")"; done
cmp <(gzip -dc results/least/offers.csv.gz) <(gzip -dc "$out/offers.csv.gz")
flags=()
if [[ "${EXACT:-0}" == 1 ]]; then flags=(--exact); fi
python -S verify_least.py "$base" "${flags[@]}"
python scripts/least_view.py "$out" "$base/least.html"
cmp least.html "$base/least.html"
echo 'Reconciled the least-group report, full plan and both original paths.'
