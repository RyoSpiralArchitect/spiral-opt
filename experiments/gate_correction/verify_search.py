"""Cross-check the frozen selection by directly comparing every admission with every veto."""
import argparse
import csv
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.gate_correction import fit, solver, study


def independent_regions(rows):
    features = {feature: np.array([float(r[feature]) for r in rows]) for feature in solver.GRID}
    atoms = {}
    for feature, levels in solver.GRID.items():
        for threshold in levels:
            for op in ("ge", "le"):
                name = f"{feature}-{op}-{threshold:.12g}"
                test = features[feature] >= threshold if op == "ge" else features[feature] <= threshold
                atoms[name] = (feature, op, threshold, test)
    yield "off", np.zeros(len(rows), dtype=bool)
    yield "any", np.ones(len(rows), dtype=bool)
    for name, entry in atoms.items():
        yield name, entry[-1]
    for a, b in combinations(sorted(atoms), 2):
        fa, oa, ta, mask_a = atoms[a]
        fb, ob, tb, mask_b = atoms[b]
        if fa != fb or (oa == "ge" and ob == "le" and ta < tb):
            yield a + "+" + b, mask_a & mask_b


def effect_matrices(rows):
    groups = (("initial", "familiar"), ("initial", "affine"), ("geometry", "familiar"), ("geometry", "affine"))
    deltas = np.zeros((len(rows), 6), dtype=np.int64)
    early = np.zeros(len(rows), dtype=bool)
    prior_affine = 0
    for i, row in enumerate(rows):
        index = groups.index((row["archive"], row["domain"]))
        strict, coarse = int(row["strict"]), int(row["coarse"])
        deltas[i, index] = strict
        deltas[i, 4 + index % 2] = coarse
        early[i] = int(row["prior"]) == 4
        if not early[i] and index % 2:
            prior_affine -= strict
    names, admits, vetoes = [], [], []
    for name, mask in independent_regions(rows):
        names.append(name)
        admits.append(deltas[mask & ~early].sum(axis=0))
        vetoes.append(-deltas[mask & early].sum(axis=0))
    return names, np.array(admits), np.array(vetoes), prior_affine


def length(name):
    return 0 if name == "off" else len(name.split("+"))


def representatives(matrix, names):
    lookup = {}
    for vector, name in zip(map(tuple, matrix), names):
        entry = (length(name), name)
        if vector not in lookup or entry < lookup[vector]:
            lookup[vector] = entry
    return [lookup[tuple(vector)] for vector in matrix], len(lookup)


def exhaustive(rows):
    names, admits, vetoes, affine_offset = effect_matrices(rows)
    a_names, a_count = representatives(admits, names)
    v_names, v_count = representatives(vetoes, names)
    sizes = (589824, 327680, 1048576, 524288)
    pooled = (sizes[0] + sizes[2], sizes[1] + sizes[3])
    unit = math.lcm(*sizes, *pooled)
    weights = np.array([unit // n for n in sizes])
    wf, wa = (unit // n for n in pooled)
    v_len = np.array([entry[0] for entry in v_names])
    best = None
    best_scores = None
    # No dominance pruning. Compare all 10,303 vetoes for each original admission.
    for (an, admission), vector in zip(a_names, admits):
        total = vetoes + vector
        worst = (total[:, :4] * weights).min(axis=1)
        sf = total[:, 0] + total[:, 2]
        sa = total[:, 1] + total[:, 3]
        cf, ca = total[:, 4], total[:, 5]
        components = (np.maximum(0, np.maximum(-cf * wf, -ca * wa)), worst <= 0,
                      -np.minimum(worst, (sa + affine_offset) * wa), -worst,
                      -(sf * wf + sa * wa), -(cf * wf + ca * wa), v_len + an)
        eligible = np.arange(len(total))
        key = []
        for component in components:
            values = component[eligible]
            smallest = values.min()
            key.append(int(smallest))
            eligible = eligible[values == smallest]
        i = min(eligible, key=lambda j: v_names[j][1])
        rule = f"admit__{admission}__veto__{v_names[i][1]}"
        rank = (*key, rule)
        if best is None or rank < best:
            best = rank
            best_scores = total[i].tolist()
    return dict(winner=best[-1], development_deltas=best_scores, legal_pairs=len(names)**2,
                unique_effect_vectors=[a_count, v_count], old_minus_t4_affine=affine_offset,
                affine_strict_vs_t4=best_scores[1]+best_scores[3]+affine_offset)


def run(root, history=None, first_cases=None):
    locked = fit.load_lock(root/"selection.json", study.LOCK)
    selection = json.loads((root/"selection.json").read_text())
    data = root/"differences.csv.gz"
    if fit.sha(data) != selection["data_sha256"] or fit.sha(root/"frontier.csv.gz") != selection["frontier_sha256"]:
        raise ValueError("development outputs differ from lock")
    if first_cases is not None:
        archived = fit.HISTORY/"followup/development/differences.csv.gz"
        with tempfile.TemporaryDirectory() as tmp:
            initial = Path(tmp)/"initial.csv.gz"
            fit.oldfit.extract(first_cases, initial)
            if fit.sha(initial) != fit.sha(archived):
                raise ValueError("initial three raw panels do not reproduce their published differences")
    if history is not None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"reconstructed.csv.gz"
            fit.extract(history, target)
            if fit.sha(target) != fit.sha(data):
                raise ValueError("published historical cases do not reproduce the training table")
    with gzip.open(data, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = exhaustive(rows)
    expected = {**selection["search"], **selection}
    if result["winner"] != locked or any(expected[k] != v for k, v in result.items()):
        raise ValueError(f"exhaustive comparison differs: {result}")
    return dict(**result, discordant_cases=len(rows), development_cases=sum(selection["group_sizes"]),
                reconstructed_from_history=history is not None, original_three_tables_compared=first_cases is not None,
                selection_sha256=study.LOCK,
                differences_sha256=fit.sha(data), verifier_sha256=fit.sha(Path(__file__)), numpy=np.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=study.SELECTION.parent)
    parser.add_argument("--history", type=Path, help="raw confirm and transfer directories from the geometry follow-up")
    parser.add_argument("--first-cases", type=Path, help="also re-extract the first three panels from their original case tables")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.development, args.history, args.first_cases), indent=2) + "\n"
    if args.write:
        with args.write.open("x") as out:
            out.write(result)
    print(result, end="")
