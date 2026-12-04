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

## Follow-up with valley geometry

The first three panels became training data for this separate attempt. The follow-up independently tested one [locked rule](results/followup/development/selection.json) on two new populations. In each follow-up CSV the five independently paid solutions, objective values, gaps, physical costs, predecision features and chosen cutoff are explicit. To keep the archive compact, each row stores one SHA-256 commitment to all five trajectories and their decision digests. The [record encoder](followup/study.py) defines the byte layout. The audit re-scores all cases, checks the deployed return against its chosen control and regenerates representative full trajectories. Add `--replay-all` to replay every paid callback and check every case commitment.

```sh
set -eu
s=experiments/gate_sweep
q="$s/followup"
r="$s/results"
url=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/gate-sweep-20261204
for stage in confirm transfer; do
  curl --fail --location --retry 3 "$url/geometry-$stage.csv.gz" -o "$r/followup/$stage/cases.csv.gz"
done
python3 -S -B "$q/verify.py" "$r/followup" --first-cases "$r"
python3 -S -B -m unittest -q experiments.gate_sweep.followup.test_followup
```

To refit and run both follow-up panels from scratch, use the three original CSVs downloaded above. The regenerated ranking and selection are deterministic. The physical sample is independent of worker count. The paper-trail files record the worker counts actually used. Source and summary checksums are pinned to this version.

```sh
set -eu
s=experiments/gate_sweep
q="$s/followup"
r="$s/results"
out=$(mktemp -d)
python3 -S -B "$q/fit.py" extract "$r" "$out/differences.csv.gz"
python3 -S -B "$q/fit.py" fit "$out/differences.csv.gz" "$out/development"
mv "$out/differences.csv.gz" "$out/development/"
cmp "$out/development/selection.json" "$r/followup/development/selection.json"
lock=99d2c852d43fb8e24d4daf9017be06028ce5c1807abb6a09cd680329fabdf4e1
for stage in confirm transfer; do
  python3 -S -B "$q/study.py" "$stage" "$out/$stage" --workers 6 \
    --selection "$out/development/selection.json" --selection-sha256 "$lock"
done
python3 -S -B "$q/verify.py" "$out" --development "$out/development" --first-cases "$r"
```

The [follow-up protocol](followup/PROTOCOL.md) gives the selection objective and the prespecified 99% intervals. To regenerate the comparison figure run `python3 experiments/gate_sweep/followup/plot.py` with Matplotlib available.
