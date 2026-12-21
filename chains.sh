#!/usr/bin/env bash
# A CPU-only cold-chain replay. Set REDUCE=1 to reconstruct the source inputs too.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cache="${SLICE_CACHE:-$PWD/cache}"
root="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$root"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo 'Select a separate output directory.' >&2; exit 2 ;;
  esac
done
sha256sum -c docs/CHAINS.sha256
src=results/chain_inputs
out="$root/chains"
mkdir -p "$out"
if [[ "${REDUCE:-0}" == 1 ]]; then
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  src="$root/chain_inputs"
  python scripts/chain_inputs.py "$cache" --out "$src" "${flags[@]}"
  python scripts/compare_arrays.py results/chain_inputs "$src"
  for file in results/chain_inputs/*.csv; do cmp "$file" "$src/$(basename "$file")"; done
fi
python -u scripts/chains.py "$src" "$out" --workers "${WORKERS:-2}"
python scripts/chain_stats.py "$src" "$out"
python -S scripts/pair_sensitivity.py --input "$out/replications.csv" --csv "$out/pairing.csv"
python scripts/chain_miss.py "$src" "$out"
python scripts/prefetch.py "$src" "$out"
python scripts/chain_view.py "$out" "$root/chains.html"
for file in results/chains/*.csv results/chains/summary.json results/chains/figure.svg; do
  cmp "$file" "$out/$(basename "$file")"
done
cmp chains.html "$root/chains.html"
if [[ "${EXACT:-0}" == 1 ]]; then
  python -S verify_chains.py --exact
fi
echo "All checkpoint charges, decisions, one-slot scenarios and error traces match."
