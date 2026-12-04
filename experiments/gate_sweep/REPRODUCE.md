# Reproduce the four-call decision experiment

Run from the repository root. Data generation, measurement and the independent verifier use the Python standard library. The measurement host ran Linux x86-64 and CPython 3.13.5. The objective functions use the system math library. Match that environment for bitwise replay of the recorded observations.

## Verify the published cases

The repository holds the rules, summaries, exact block parameters and example evaluation histories. The [data release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/gate-sweep-20261204) supplies one compressed CSV per stage. Each CSV row contains the matched executions for one objective and budget. The screen also stores its complete bit mask of early-switch choices. Confirmation rows record the deployed solver's decision and its full paid-trajectory digest.

```sh
set -eu
s=experiments/gate_sweep
r="$s/results"
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-sweep-20261204
for stage in screen confirm transfer; do
  curl --fail --location --retry 3 "$url/$stage.csv.gz" -o "$r/$stage/cases.csv.gz"
done
python3 -S -B "$s/verify.py" "$r"
python3 -S -B -m unittest -q experiments.gate_sweep.test_solver
```

## Regenerate the experiments

Use a fresh output directory. Each stage requires a new destination. The screen measures both possible fixed-horizon outcomes, the parent and the older reference. The holdouts additionally execute the actual selected optimizer independently. The hash below pins both holdouts to the same developmental result. When reproducing the published choice, compare the selected ID with the archived winner before interpreting the holdout.

```sh
set -eu
s=experiments/gate_sweep
out=$(mktemp -d)
python3 -S -B "$s/study.py" screen "$out/screen" --workers 12
lock=$(python3 -S -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$out/screen/summary.json")
for stage in confirm transfer; do
  python3 -S -B "$s/study.py" "$stage" "$out/$stage" --workers 8 \
    --selection "$out/screen/summary.json" --selection-sha256 "$lock"
done
python3 -S -B "$s/verify.py" "$out" --write "$out/verification.json"
```

The verifier reads the new raw records and earlier archived parameter manifests in the repository. It checks matched costs and hashes, recalculates gate decisions and hit counts, rebuilds the development ranking, recomputes paired uncertainty and numerically replays a sample. The [protocol](PROTOCOL.md) gives the seeds, eligibility criteria and scope of the confirmation. With Matplotlib available, regenerate the illustration with `python3 experiments/gate_sweep/plot.py --results experiments/gate_sweep/results --output /tmp/spiral-opt-gates.png`.
