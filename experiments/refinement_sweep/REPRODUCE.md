# Reproduce the nine refinement-sweep stages

The five-stage sweep selects a local refinement rule. The grid-phase replication and three-stage interpolation-schedule study follow up on observations from that sweep. Published summaries, selections, checksums and plots are in [results/](results/). The [main protocol](PROTOCOL.md), [grid-phase protocol](PHASE_PROTOCOL.md) and [precision protocol](PRECISION_PROTOCOL.md) define the decisions.

## Environment

Start in the repository root on Linux or macOS. The recorded benchmark environment used CPython 3.13.5, NumPy 2.3.5, SciPy 1.17.0 and six worker processes on Linux x86-64. The development requirements include pytest and Matplotlib. The scripts below use a POSIX shell and an unused directory for outputs.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -r requirements-dev.txt
scripts="$PWD/experiments/refinement_sweep"
published="$scripts/results"
work=$(mktemp -d)
echo "$work"
mkdir "$work/download" "$work/analysis" "$work/measure"
python -m pytest -q --import-mode=importlib "$scripts"
```

## Verify or reanalyze archived records

The two public releases contain nine compressed CSVs. Each matching published summary contains the SHA-256 of its raw gzip bytes. [Five main stages](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/refinement-sweep-20261204) · [Four follow-up stages](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/refinement-followups-20261204)

```sh
base=https://github.com/RyoSpiralArchitect/spiral-opt/releases/download
for stage in screen race confirm transfer neighbors phase tune check novel; do
  case "$stage" in
    screen|race|confirm|transfer|neighbors) tag=refinement-sweep-20261204 ;;
    *) tag=refinement-followups-20261204 ;;
  esac
  curl --fail --location --retry 3 "$base/$tag/$stage.csv.gz" -o "$work/download/$stage.csv.gz" || exit 1
done

python - "$published" "$work/download" <<'PY'
import hashlib, json, sys
from pathlib import Path
published, raw = map(Path, sys.argv[1:])
for stage in "screen race confirm transfer neighbors phase tune check novel".split():
    expected = json.loads((published / f"{stage}.json").read_text())["raw_sha256"]
    with (raw / f"{stage}.csv.gz").open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(f"{stage}: checksum mismatch")
    print(stage, actual)
PY
```

The standalone analyzer for the five main stages validates trial coverage, numerical outputs and callback counts before recomputing the summaries. The following uses the archived screen and race selections. For the four follow-ups, the measurement commands in the next section produce the raw file and summary together.

```sh
analyze_archived() {
  stage=$1
  shift
  python "$scripts/analyze.py" "$stage" "$work/download/$stage.csv.gz" "$work/analysis/$stage.json" "$@"
}
analyze_archived screen
analyze_archived race --selection "$published/screen.json"
for stage in confirm transfer neighbors; do
  analyze_archived "$stage" --selection "$published/race.json" || exit 1
done
python "$scripts/plot.py" "$work/analysis/confirm.json" "$work/analysis/transfer.json" \
  "$work/analysis/neighbors.json" "$work/analysis/refinement_sweep.png"
```

## Rerun the measurements

Use the same activated environment and shell variables. Each command writes fresh files under `$work/measure`. The published main study used the screen shortlist to select one race winner before opening confirmation, transfer or neighbors. The neighbors data motivated the separate phase test. The race data motivated the precision study, whose tuning stage selects one schedule for both verification panels.

| Stage | Blocks | Input or fixed comparison |
|---|---:|---|
| screen | 192 | All 216 candidate configurations and four controls |
| race | 512 | Shortlist from screen |
| confirm | 1,536 | Winner from race, six familiar families |
| transfer | 1,024 | Same race winner, four new families |
| neighbors | 768 | Same race winner and every canonical one-setting neighbor |
| phase | 2,048 | Fixed endpoint-grid versus shifted-grid comparison |
| tune | 384 | Fourteen schedules on the frozen race-winner geometry |
| check | 1,024 | Schedule from tune, six familiar families |
| novel | 768 | Same schedule, four transfer families |

```sh
out="$work/measure"
measure_stage() {
  stage=$1
  shift
  python "$scripts/run.py" "$stage" "$out/$stage.csv.gz" --workers 6 "$@" &&
    python "$scripts/analyze.py" "$stage" "$out/$stage.csv.gz" "$out/$stage.json" "$@"
}
measure_stage screen && measure_stage race --selection "$out/screen.json" || exit 1
for stage in confirm transfer neighbors; do
  measure_stage "$stage" --selection "$out/race.json" || exit 1
done

python "$scripts/phase_check.py" "$out/phase.csv.gz" "$out/phase.json" --workers 6
python "$scripts/schedule_study.py" tune "$out/tune.csv.gz" "$out/tune.json" --workers 6 || exit 1
for stage in check novel; do
  python "$scripts/schedule_study.py" "$stage" "$out/$stage.csv.gz" "$out/$stage.json" \
    --selection "$out/tune.json" --workers 6 || exit 1
done
python "$scripts/plot.py" "$out/confirm.json" "$out/transfer.json" "$out/neighbors.json" \
  "$out/refinement_sweep.png"
python "$scripts/plot_precision.py" --check "$out/check.json" --novel "$out/novel.json" \
  --output "$out/precision.png"
```

Compare each generated JSON with its [published counterpart](results/) for selections, target rates, paired intervals and gate decisions. The main runner also writes a `.csv.gz.meta.json` file per stage with hashes, numerical library versions and elapsed time. Floating-point results can vary across platforms; the downloaded records and their recorded hashes identify the data used in the report.
