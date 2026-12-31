"""Frozen historical replication. Replay every earlier prompt in the error stratum."""

import io
import json

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_initials_verify as v
from experiments.cale import pivot_last_reads_outside as cohorts
from experiments.cale.causal_stats import check

p = v.p
ROOT = p.ROOT
# Held-out source: first context, list wording, last item. Average both panels, blocks and jobs.
TRAIN = tuple(i for i, (c, n) in enumerate(p.prev.ROWS) if not c and n % 4 == 1)
HISTORY = tuple(
    (n, j)
    for n, mod, _, _ in cohorts.COHORTS
    for j, (ctx, row) in enumerate(mod.ROWS)
    if ctx == 1 and row % 4 == 2
)
STUDIES = {n: (mod, label) for n, mod, label, _ in cohorts.COHORTS}
SITES = ("word34", "post", "body", "tail", "late", "markers", "first", "second", "last")
EDITS = (*SITES, "axis", "rest", "mean", "rotation", "negative", "sum")
ARMS = ("native", *EDITS)
PLAN = {
    "source": lab_plan.digest(p.PLAN),
    "train": TRAIN,
    "history": HISTORY,
    "arms": ARMS,
    "743": "Prespecified before inspecting 738 scores. Replicate all prior second-context sequence-first cases from 713,720,726,732 with no filtering by answer. Both placements. Exact native uppercase vocabulary hash and scores required. Change only token 31. Report all 3072 pairs, and the 2318 excluding U, separately. Count all original 45 out-of-list U wins, new U and C errors, exact winners and ties. No p-values from this historical stratum.",
    "744": "Take ONE signed mean capital-minus-uppercase displacement at 34 entrance, positions 58 and 61 together, from the independent 738 first-context list-last prompts only. Use all panels, placements, blocks and shards, without using error reports. Compare mean with its negative and equal-norm 90 degree rotation in recipient states. Also split the paired change along this fixed axis, residual, and recast sum. For standalone transfer require mean R>.5 toward actual late in both directions and every cohort, beating rotation, negative and rest. For paired projection require axis above half beating rest and rotation, rest below half. Sum must reproduce the late input and every output exactly. Report R toward style separately and count actual changed unique winner matches and new changes. No inference of deployment readiness, saved knowledge or task generality.",
}


def spec():
    return {
        "plan": lab_plan.digest(PLAN),
        "previous": lab_plan.digest(p.spec()),
        "index": p.spec()["index"],
    }


def bundle(root):
    hashes = []
    directions = []
    for job in range(3):
        raw = (root / f"pivot-738/directions-{job}.npy").read_bytes()
        a = json.loads((root / f"pivot-738/chain-{job}.json").read_bytes())
        check(
            a["job"] == job and a["spec"] == p.spec() and a["directions"] == v.sha(raw),
            "source",
        )
        mat = np.load(io.BytesIO(raw), allow_pickle=False)
        v.geometry(a["rows"], mat)
        directions.extend(mat[list(TRAIN)])
        hashes.append(v.sha(raw))
    vector = np.mean(directions, axis=0)
    check(
        len(directions) == 12
        and np.isfinite(vector).all()
        and np.linalg.norm(vector) > 0,
        "mean",
    )
    return vector, hashes


def export(root):
    dest = root / "pivot-743"
    v0, seals = bundle(root)
    with (dest / "direction.npy").open("xb") as f:
        np.save(f, v0, allow_pickle=False)
    meta = {
        "spec": spec(),
        "train": list(TRAIN),
        "shards": seals,
        "dtype": "float64",
        "width": 8192,
        "sites": [58, 61],
        "layerInput": 34,
        "increment": "capital minus uppercase",
        "weights": v.sha((dest / "direction.npy").read_bytes()),
    }
    with (dest / "direction.json").open("x") as f:
        print(json.dumps(meta, sort_keys=True), file=f)
    return meta


def load(root):
    dest = root / "pivot-743"
    raw = (dest / "direction.npy").read_bytes()
    manifest = json.loads((dest / "direction.json").read_bytes())
    check(
        manifest["weights"] == v.sha(raw)
        and manifest["spec"] == spec()
        and manifest["train"] == list(TRAIN)
        and manifest["dtype"] == "float64"
        and manifest["width"] == 8192
        and manifest["sites"] == [58, 61]
        and manifest["layerInput"] == 34
        and manifest["increment"] == "capital minus uppercase",
        "metadata",
    )
    m = np.load(io.BytesIO(raw), allow_pickle=False)
    check(
        m.shape == (2, 8192)
        and m.dtype == np.float64
        and np.isfinite(m).all()
        and np.linalg.norm(m) > 0,
        "direction",
    )
    return m, manifest


def layout(number, i):
    mod, _ = STUDIES[number]
    c, n = mod.ROWS[i]
    check(c == 1 and n % 4 == 2, "historical stratum")
    return mod.Panel(c), n


def encode(tok, job):
    seq = []
    for number, i in HISTORY:
        part, n = layout(number, i)
        row = []
        for pair in part.words(n)[job::3]:
            for word in pair:
                prompt = p.diction.FRAMES[3]

                def template(label, prompt=prompt):
                    return ((prompt.replace("uppercase", label), ("first", "last")),)

                a, b = [
                    p.diction.prev.templates.task.encode(tok, word, template(l))[0]
                    for l in p.CUES
                ]
                check(
                    len(a) == len(b) == 64
                    and (a[31], b[31]) == p.TOKENS
                    and a[:31] == b[:31]
                    and a[32:] == b[32:],
                    "single word",
                )
                row.append((a, b))
        check(len(row) == 64, "prompt count")
        seq.extend([list(s) for s in zip(*row, strict=True)])
    return seq


def anchors(root, job):
    data = {}
    for num, (mod, label) in STUDIES.items():
        file = (root / f"pivot-{num}/chain-{job}.json").read_bytes()
        manifest = json.loads((root / f"pivot-{label}.json").read_bytes())
        z = json.loads(file)
        check(
            v.sha(file) == manifest["sources"][job]
            and z["job"] == job
            and z["spec"] == manifest["spec"] == mod.spec()
            and z["tokens"] == manifest["tokens"][job],
            "prior",
        )
        data[num] = {(a, b): z["rows"][k] for k, (a, b) in enumerate(mod.ROWS)}
    return [data[num][STUDIES[num][0].ROWS[i]] for num, i in HISTORY]


if __name__ == "__main__":
    print(export(ROOT))
