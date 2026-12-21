#!/usr/bin/env bash
# Pure CPU replay on included correctness arrays. REDUCE=1 starts from source.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cache="${SLICE_CACHE:-$PWD/cache}"
root="${SLICE_OUT:-$PWD/rerun}"
for path in "$cache" "$root"; do
  case "$(realpath -m "$path")/" in
    "$(realpath results)/"*|"$(realpath .)/") echo "Choose a separate cache and output folder" >&2; exit 2 ;;
  esac
done
sha256sum -c docs/CHECKPOINTS.sha256
src="$root/checkpoints"
mkdir -p "$root/trajectory" "$root/checkpoints"
if [[ "${REDUCE:-0}" == 1 ]]; then
  flags=()
  if [[ "${OFFLINE:-0}" == 1 ]]; then flags=(--offline); fi
  python scripts/artifacts.py "$cache" traces/ "${flags[@]}"
  python scripts/datadecide.py "$cache" "$src" c4 dclm-baseline dolma1.7 fineweb-edu
  python scripts/compare_arrays.py results/checkpoints "$src"
else
  # Keep the rerun independently verifiable without the original results tree.
  for mix in c4 dclm-baseline dolma1.7 fineweb-edu; do
    cp -- "results/checkpoints/$mix.csv" "results/checkpoints/$mix-"*.npz "$src/"
  done
fi
python scripts/check_profile.py "$root/checkpoints"
cmp "$root/checkpoints/exact.csv" results/checkpoints/exact.csv
python -u scripts/checkpoints.py "$src" "$root/trajectory" --workers "${WORKERS:-2}"
python scripts/checkpoint_stats.py "$root/trajectory"
flags=()
if [[ "${EXACT:-0}" == 1 ]]; then flags=(--exact); fi
python -S verify_trajectories.py "$root" "${flags[@]}"
python scripts/missed.py "$src" "$root/trajectory"
python scripts/trajectory_view.py "$root/trajectory" "$root/trajectory.html"
for p in results/trajectory/*.csv results/trajectory/summary.json results/trajectory/misses.json results/trajectory/figure.svg; do
  cmp "$p" "$root/trajectory/$(basename "$p")"
done
for p in results/trajectory/*.csv.gz; do
  cmp <(gzip -dc "$p") <(gzip -dc "$root/trajectory/$(basename "$p")")
done
cmp "$root/trajectory.html" trajectory.html
echo "Trajectory replay and recorded decisions match."
