#!/usr/bin/env bash
# Rebuild exact first-failure certificates, retaining each run and task.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0
base="${SLICE_OUT:-$PWD/rerun}"
case "$(realpath -m "$base")/" in
  "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate replay directory.' >&2; exit 2 ;;
esac
sha256sum -c docs/PRICE-OF-ORDER.sha256 docs/PEAKS.sha256
mkdir -p "$base"
run="$(mktemp -d "$base/order-XXXXXXXX")"
echo "Reconstruction in $run"
python -B -S scripts/order_study.py results "$run/order"
for panel in development additional; do
  cmp <(gzip -dc "$run/order/$panel.json.gz") <(gzip -dc "results/order/$panel.json.gz")
done
python -B -S verify_order.py --witness "$run/order" --exact
