# Rerun the terminal cutoff comparison

Run the commands from the repository root. Measurements use the Python standard library. The recorded environment was Linux x86-64 with CPython 3.13.5 and eight CPU workers. The per-stage summaries contain source, selection and raw-byte checksums; the archived blocks contain the exact parameters used on Linux. Platform math libraries can produce different intermediate floating-point values on these objectives. Use the measurement environment for bitwise trace verification.

## Reanalyze the public trial records

The [trial data release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/terminal-sweep-20261204) contains one gzip CSV per stage. Summaries, block manifests and representative traces are in [results](results/). Download the trials beside these files to run both independent verifiers.

```sh
set -eu
s=experiments/terminal_sweep
r="$s/results"
base=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/terminal-sweep-20261204
for stage in screen confirm transfer; do
  curl --fail --location --retry 3 "$base/$stage.csv.gz" -o "$r/$stage/trials.csv.gz"
done
for stage in confirm transfer; do
  curl --fail --location --retry 3 "$base/near-$stage.csv.gz" -o "$r/neighbors/$stage/trials.csv.gz"
done
python3 -S -B "$s/verify_neighbors.py" "$r" "$r/neighbors"
python3 -S -B "$s/verify.py" "$r/screen" "$r/confirm" "$r/transfer"
```

## Rerun selection and confirmation

Each command requires a new output directory. Selection uses both domains on the screen. Confirmation reads the locked winner from the screen summary. Both controls execute independently in every matched case. Every candidate uses the parent's ordered, paid observations through callback B−T; the measured trajectories record whether the final T calls actually went into polishing.

```sh
set -eu
s=experiments/terminal_sweep
out=$(mktemp -d)
python3 -S -B "$s/study.py" screen "$out/screen" --workers 8
for stage in confirm transfer; do
  python3 -S -B "$s/study.py" "$stage" "$out/$stage" --workers 8 \
    --selection "$out/screen/summary.json"
done
python3 -S -B "$s/verify.py" "$out/screen" "$out/confirm" "$out/transfer"
for stage in confirm transfer; do
  python3 -S -B "$s/neighbors.py" "$stage" "$out/neighbors/$stage" --workers 8 --selection "$out/screen/summary.json"
done
python3 -S -B "$s/verify_neighbors.py" "$out" "$out/neighbors"
python3 -S -B -m unittest -q experiments.terminal_sweep.test_solver
```

The independent sampling unit is the parameter block, with sixteen family, width and budget combinations in each domain. Rates for a given holdout are computed on matched cases from that holdout. The ranked screen is exploratory. [Decision protocol](PROTOCOL.md)

The two neighboring-cutoff panels use the [prespecified direct comparisons](NEIGHBORS.md). The [main audit](results/verification.json) and [neighbor audit](results/neighbors/verification.json) include independent numerical replays and source hashes. The original figure uses the three main summaries. With Matplotlib available, run `python3 experiments/terminal_sweep/plot.py --results experiments/terminal_sweep/results --output /tmp/spiral-opt-cutoffs.png`.
