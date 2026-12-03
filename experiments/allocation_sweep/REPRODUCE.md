# Reproduce the allocation sweeps

All three studies use only the Python standard library for measurement. The recorded host was Linux x86-64 with CPython 3.13.5, eight CPU workers, and one thread per numerical library. The archived objectives include transcendental functions. To check complete evaluation hashes, reproduce in the original numerical environment. The machine-readable reports name the exact code and data hashes. The Matplotlib figure and pytest suite are optional. Run the following from the repository root.

## Reanalyze the published measurements

Download the eight compressed trial CSVs. The stage summaries and first-case examples are already in the checkout. The verifier checks the raw bytes, regenerates the centers, checks all paired costs and both target thresholds, reconstructs the screen ranking and bootstrap intervals, and replays representative numerical traces.

```sh
set -eu
s=experiments/allocation_sweep
r="$s/results"
tag=allocation-sweep-20261204
base="https://github.com/RyoSpiralArchitect/spiral-opt/releases/download/$tag"
for stage in screen confirm transfer relief-screen relief-confirm relief-transfer route-confirm route-transfer; do
  curl --fail --location --retry 3 "$base/$stage.csv.gz" -o "$r/$stage/trials.csv.gz"
done
python3 -S -B "$s/verify.py" "$r/screen" "$r/confirm" "$r/transfer"
python3 -S -B "$s/verify.py" --series relief "$r/relief-screen" "$r/relief-confirm" "$r/relief-transfer"
python3 -S -B "$s/route_verify.py" "$r/route-confirm" "$r/route-transfer"
```

[Public raw data](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/allocation-sweep-20261204) · [First verification](results/verification.json) · [Relief verification](results/relief-verification.json) · [Routing verification](results/routed-verification.json)

## Rerun the optimizers

Each run needs a new output directory. Each stage writes its own summary, compressed CSV and examples. The first case in each stage also incurs replay-only evaluations. Per-trial costs and all published success rates count only the scored runs. Checkouts at the screen freezes and commits locking the winners are listed in the [research report](REPORT.ja.md).

```sh
set -eu
s=experiments/allocation_sweep
out=$(mktemp -d)
for series in first relief; do
  case "$series" in
    first) runner="$s/study.py" ;;
    relief) runner="$s/relief_study.py" ;;
  esac
  python3 -S -B "$runner" screen "$out/$series/screen" --workers 8
  for stage in confirm transfer; do
    python3 -S -B "$runner" "$stage" "$out/$series/$stage" \
      --selection "$out/$series/screen/summary.json" --workers 8
  done
done
python3 -S -B -m unittest -q experiments.allocation_sweep.test_solver experiments.allocation_sweep.test_relief experiments.allocation_sweep.test_routed
```

For any row, its stage seed, block number, family, width, budget and rule identify the run. Call the relevant solver with `capture=True` on the regenerated objective to recover its decisions. Each candidate trace records the action, context endpoints and paid coordinate and value. A plain big-endian binary64 hash over all ordered (x, f(x)) pairs is checked independently. Each first-stage scout prefix is compared bit by bit through its digest against the published `p12-interleave` on the same case. The reference decision trace can also be reconstructed with the earlier uniform-scout implementation; the verifier checks its complete observations against the original control.

## Fixed router on the two larger panels

```sh
r=experiments/allocation_sweep/results
s=experiments/allocation_sweep
for stage in confirm transfer; do
  python3 -S -B "$s/route_study.py" "$stage" "$out/routing/$stage" --workers 8
done
```

Each routing-stage CSV contains all three independently paid arms. Its scorer reconstructs the routing decision from the paid scout and compares the entire ordered observations to the chosen stand-alone branch. Internal reads of the uniform prefix and of the incumbent trace use already paid values. Those reads have separate ledger fields.

All eight measured block manifests are archived as `blocks.json.gz` alongside their corresponding summaries. Decompressed bytes match `blocks_sha256`. The supplemental sampler below compares native generation to the frozen Linux coefficients and reports agreement for full traces, final points, callback counts and target attainment on the first two sweeps. A platform may reproduce the final point and both hit decisions even when intermediate floating-point observations differ.

```sh
python3 -S -B "$s/cross_host.py" "$r" --relief
```
