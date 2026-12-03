"""Compare complete logical and external-evaluation hashes across hosts by trial."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import struct
import sys


KEY = ("task", "seed", "budget", "polisher", "mode")
DIGESTS = ("logical_result_sha256", "external_physical_sha256")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_rows(path):
    rows = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            key = tuple(row[k] for k in KEY)
            if key in rows:
                raise ValueError(f"duplicate row {key}")
            rows[key] = row
    return rows


def compare(out):
    work = out / "work"
    evidence = out / "evidence"
    archive = out / "archive_results"
    fresh = work / "results"
    freeze = json.loads((work / "freeze.json").read_text())
    tasks = [p["name"] for p in json.loads((work / "manifest.json").read_text())]
    groups = list(product(tasks, freeze["seeds"], freeze["budgets"], freeze["polishers"]))
    modes = freeze["modes"]
    expected = {group + (mode,) for group in groups for mode in modes}
    prior = load_rows(archive / "runs.jsonl.gz")
    current = load_rows(fresh / "runs.jsonl.gz")
    if prior.keys() != expected or current.keys() != expected:
        raise ValueError("rows differ from the full manifest design")
    provenance = {
        "revision": "882e6f8402833e560ae31e9405e60034cebec4c2",
        "frozen_source_sha256": {name: file_hash(work / name) for name in freeze["hashes"]},
        "manifest_sha256": file_hash(work / "manifest.json"),
        "archive_runs_sha256": file_hash(archive / "runs.jsonl.gz"),
        "new_runs_sha256": file_hash(fresh / "runs.jsonl.gz"),
        "new_traces_sha256": file_hash(fresh / "query_traces.jsonl.gz"),
    }
    assert provenance["frozen_source_sha256"] == freeze["hashes"]
    assert provenance["manifest_sha256"] == json.loads((work / "manifest_seal.json").read_text())["sha256"]
    assert provenance["archive_runs_sha256"] == json.loads((archive / "completion.json").read_text())["results_sha256"]
    assert provenance["new_runs_sha256"] == json.loads((fresh / "completion.json").read_text())["results_sha256"]
    assert provenance["new_traces_sha256"] == json.loads((fresh / "completion.json").read_text())["traces_sha256"]
    (evidence / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    metrics = ("full_logical_hash", "physical_hash", "both_hashes", "x_bits", "fun_bits", "physical_calls")
    totals = Counter(dict.fromkeys(metrics, 0))
    by_polisher = defaultdict(lambda: Counter(dict.fromkeys(metrics, 0)))
    logical_fields = Counter()
    mismatched_rows = 0
    with (evidence / "mismatches.jsonl").open("w") as details:
        for group in groups:
            agreement = dict.fromkeys(metrics, True)
            for mode in modes:
                key = group + (mode,)
                a, b = prior[key], current[key]
                valid = a["error"] is None and b["error"] is None
                same_logical = valid and a[DIGESTS[0]] == b[DIGESTS[0]]
                same_physical = valid and a[DIGESTS[1]] == b[DIGESTS[1]]
                same = [same_logical, same_physical, same_logical and same_physical]
                for field in ("x", "fun"):
                    same.append(valid and struct.pack(">d", a[field]) == struct.pack(">d", b[field]))
                same.append(valid and a["nfev"] == b["nfev"])
                for name, matches in zip(metrics, same):
                    agreement[name] &= matches
                if not all(same):
                    mismatched_rows += 1
                    previous_logical = a.get("logical_result", {})
                    new_logical = b.get("logical_result", {})
                    fields = sorted(k for k in previous_logical.keys() | new_logical.keys()
                                    if k not in previous_logical or k not in new_logical
                                    or canonical(previous_logical[k]) != canonical(new_logical[k]))
                    logical_fields.update(fields)
                    sessions = []
                    for i, (old, new) in enumerate(zip(previous_logical.get("polish_sessions", []),
                                                        new_logical.get("polish_sessions", []))):
                        delta = sorted(k for k in old.keys() | new.keys()
                                       if k not in old or k not in new or canonical(old[k]) != canonical(new[k]))
                        sessions.append({"session": i, "changed_fields": delta,
                                         "archive": {k: old[k] for k in ("n_start", "n_end", "query_prefix_start", "query_prefix_end")},
                                         "rerun": {k: new[k] for k in ("n_start", "n_end", "query_prefix_start", "query_prefix_end")}})
                    extract = (*DIGESTS, "x", "fun", "nfev", "error")
                    data = {**dict(zip(KEY, key)), "changed_stored_logical_fields": fields,
                            "polish_sessions": sessions,
                            "archive": {k: a.get(k) for k in extract},
                            "rerun": {k: b.get(k) for k in extract}}
                    details.write(canonical(data) + "\n")
            totals.update(agreement)
            by_polisher[group[3]].update(agreement)
    path = evidence / "mismatches.jsonl"
    compressed = path.with_suffix(".jsonl.gz")
    # Deterministic gzip header, including for an empty discrepancy table.
    with compressed.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as dest:
        with path.open("rb") as source:
            shutil.copyfileobj(source, dest)
    path.unlink()
    counts = Counter(g[3] for g in groups)
    report = {"groups": len(groups), "rows": len(current), "modes": modes,
              "group_matches_require_all_modes": True, "matching_groups": dict(totals),
              "matching_groups_by_polisher": {p: {"groups": counts[p], **c} for p, c in by_polisher.items()},
              "rows_with_any_discrepancy": mismatched_rows,
              "changed_stored_logical_fields_by_row": dict(logical_fields),
              "mismatch_file_sha256": file_hash(compressed)}
    result = json.dumps(report, indent=2) + "\n"
    (evidence / "comparison.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
