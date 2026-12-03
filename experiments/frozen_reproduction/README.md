# Frozen v0.18 panel reproduction

On 2026-12-04 (JST), all 1,152 paired groups agreed across value reuse, heavy session replay and compact session replay on a second Linux x86-64 environment. The independent audit read all 2,654,208 requests and found zero violations. Compared with the distributed results, 1,151 groups reproduced both transcript hashes across all three modes. The final coordinate, objective value and number of physical evaluations matched the archive in every group.

| Check | Result |
| --- | ---: |
| Unit tests passed | 235 / 235 |
| Completed runs | 3,456 / 3,456 |
| Groups with within-host logical and physical parity | 1,152 / 1,152 |
| Physical objective calls across runs | 2,634,360 |
| Raw-cache hits | 19,848 |
| Replayed sessions / replayed requests | 3,462 / 10,440 |
| Archive-identical logical and physical hashes, L-BFGS-B | 383 / 384 groups |
| Archive-identical hashes, contract_both | 384 / 384 groups |
| Archive-identical hashes, contract_secant | 384 / 384 groups |

The archive discrepancy occurred on `b01_near_coarse`, seed 0, budget 1,024, with L-BFGS-B. It appears in all three modes. At the beginning of the first polish session the query-prefix digest matched through request 163. By the end of the session, at request 195, it differed. Among the stored logical-result fields, the differences were confined to the query digest and the session prefix digests. The final coordinate was −2.5951049192369786, the objective was −1.7734281976312245 and all modes made 1,018 physical calls on both hosts. The distributed ZIP omits the original per-request trace, which leaves the exact first differing coordinate or value and its numerical magnitude unresolved. Per-mode hashes and session boundaries appear in the [discrepancy records](evidence/mismatches.jsonl.gz).

Both environments used Python 3.13.5, NumPy 2.3.5 and SciPy 1.17.0. The Python compiler builds, kernels and glibc versions differed. These observations leave the cause of the discrepancy open. This run repeats the frozen cases and addresses reproducibility. See the original [environment](../../freeze.json), the [new environment](evidence/environment.json), the [cross-host counts](evidence/comparison.json) and the [independent audit](evidence/trace_audit.json).

## Reproduce

From the repository root, create an environment outside the repository and choose a new output directory. The script extracts the frozen revision `882e6f8402833e560ae31e9405e60034cebec4c2`, verifies the source and manifest seals and runs the two-worker panel with a single thread per numerical library. It preserves the original and fresh result files separately.

```bash
run_dir=$(mktemp -d)
uv venv --python 3.13.5 "$run_dir/venv"
uv pip install --python "$run_dir/venv/bin/python" numpy==2.3.5 scipy==1.17.0 pytest==9.0.2
PYTHON="$run_dir/venv/bin/python" bash experiments/frozen_reproduction/reproduce.sh "$run_dir/output"
```

## Raw outputs

The [reproduction release](https://github.com/RyoSpiralArchitect/spiral-opt/releases/tag/frozen-reproduction-20261204) provides the files from this run. The audit recomputes the logical and physical hashes from the request records. To verify the downloaded compressed files, compare their SHA-256 values with [provenance.json](evidence/provenance.json). A fresh run embeds timing and gzip metadata, so the cross-host comparison checks each trial's numerical transcript hashes.

| File | Bytes |
| --- | ---: |
| `runs.jsonl.gz` | 6,030,834 |
| `query_traces.jsonl.gz` | 83,407,825 |
