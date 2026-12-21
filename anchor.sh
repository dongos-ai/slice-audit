#!/usr/bin/env bash
# Compare two ways to disclose a planned minimum on the incumbent panel.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
base="${SLICE_OUT:-$PWD/rerun}"
case "$(realpath -m "$base")/" in
  "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate replay directory.' >&2; exit 2 ;;
esac
sha256sum -c docs/DECISIONS.sha256 docs/LEAST.sha256 docs/ANCHOR.sha256
if [[ "${REDUCE:-0}" == 1 ]]; then
  bash least.sh
else
  mkdir -p "$base/decision_inputs" "$base/decisions" "$base/least"
  cp results/decision_inputs/*.{csv,npz} "$base/decision_inputs/"
  cp results/decisions/{paths.csv,offers.csv.gz} "$base/decisions/"
  cp results/least/{paths.csv,offers.csv.gz} "$base/least/"
fi
out="$base/anchor"
python -S scripts/anchor_price.py
python -S scripts/anchor_floor.py
python -S scripts/anchor_exception.py
python -S scripts/anchor_menu.py
python -S scripts/anchor_draw.py --small --turns 5 --seed 7
python scripts/anchor_study.py "$base/decision_inputs" "$base/least" "$out" --workers "${WORKERS:-2}"
for f in results/anchor/*.{csv,json}; do cmp "$f" "$out/$(basename "$f")"; done
cmp <(gzip -dc results/anchor/offers.csv.gz) <(gzip -dc "$out/offers.csv.gz")
flags=()
if [[ "${EXACT:-0}" == 1 ]]; then flags=(--exact); fi
python -S verify_anchor.py "$base" "${flags[@]}"
python -S scripts/anchor_cross.py "$base"
python -S scripts/anchor_uses.py "$base"
echo 'Matched the repeated-model panel, all three controls and the cost decomposition.'
