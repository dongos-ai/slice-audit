#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
base="${SLICE_OUT:-$PWD/rerun}"
case "$(realpath -m "$base")/" in
  "$(realpath results)/"*|"$(realpath .)/") echo 'Choose a separate replay directory.' >&2; exit 2 ;;
esac
mkdir -p "$base"
run="$(mktemp -d "$base/censored-XXXXXXXX")"
echo "Reconstruction in $run"
sha256sum -c docs/BATCHES.sha256 docs/ACQUISITION.sha256 docs/CENSORED.sha256 docs/ORDERING.sha256 docs/FITTED-ORDER.sha256
for order in large small; do
  python -B -m scripts.censored_study collect results fit "$order" "$run/$order-fit.json.gz"
  # The fitting process receives only censored observations on training runs.
  python -B -m scripts.censored_study fit "$run/$order-fit.json.gz" "$run/$order-plan.json.gz"
done
for order in large small; do
  python -B -m scripts.censored_study collect results test "$order" "$run/$order-test.json.gz"
done
for f in results/censored/*.json.gz; do
  cmp <(gzip -dc "$f") <(gzip -dc "$run/$(basename "$f")")
done
python -B -S verify_censored.py --folder "$run"
python -B -m scripts.censored_witness results "$run"
python -B -S scripts/acquisition_price.py results --folder "$run"
python -B -m scripts.learn_study results "$run/learning"
for f in results/learning/*.json; do cmp "$f" "$run/learning/$(basename "$f")"; done
python -B -S scripts/learn_certificate.py results --folder "$run/learning"
python -B -S scripts/insertion_floor.py results --folder "$run/learning"
python -B -m scripts.batch_study results "$run/batches" --controls
for f in results/batches/*.json.gz results/batches/*/*.json.gz; do
  cmp <(gzip -dc "$f") <(gzip -dc "$run/batches/${f#results/batches/}")
done
python -B -S scripts/batch_certificate.py results --folder "$run/batches"
echo 'Matched all logs, sharp cost bounds, selective purchases and learned orders.'
