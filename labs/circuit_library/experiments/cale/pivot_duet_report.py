"""Independent 241 analysis with paired endpoints, component swaps and sign tests."""

import json
from math import comb

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_duet as d
from experiments.cale import pivot_quill_report as r
from experiments.cale.causal_stats import check

I = {arm: i for i, arm in enumerate(d.ARMS)}
LIMIT = 0.025 / 256


def load(root):
    check(preflight.read(root / "pivot-duet-inputs.json") == d.spec(), "frozen")
    hashes = {}
    src = r.screen.raw.read(root / "pivot-quill.json", hashes)
    hashes["pivot-quill.json"] = hashes.pop(root.name + "/pivot-quill.json")
    bank = src["banks"][1]
    check(
        [bank["ids"][3], bank["matched"][3]] == list(d.COLUMNS)
        and src["spec"] == d.p.spec(),
        "selection",
    )
    norms = np.asarray(src["norms"])[list(d.COLUMNS)]
    parts = None
    jobs = []
    for j in range(3):
        job = r.screen.raw.read(root / f"pivot-383/duet-{j}.json", hashes)
        parts = parts or job["parts"]
        check(
            job["job"] == j
            and job["spec"] == d.spec()
            and job["layout"] == lab_plan.digest(d.layout(j))
            and r.digest(job["tokens"])
            and job["permutation_layers"] == 40
            and job["weight"] == src["weight"]
            and job["parts"] == parts
            and set(parts) == {"gate_proj", "up_proj"}
            and all(r.digest(v) for v in parts.values())
            and np.allclose(r.numbers(job["norms"], (2,), True), norms, rtol=1e-10)
            and len(job["rows"]) == 6,
            "worker",
        )
        for row in job["rows"]:
            check(
                set(row["scores"]) == set(row["distance"]) == set(d.ARMS)
                and row["scores"]["restore"] == row["scores"]["clean"],
                "recovery",
            )
            for arm, z in row["scores"].items():
                r.screen.validate(z)
                v = r.numbers(row["distance"][arm], (64,), True)
                check(arm not in ("clean", "restore") or not v.any(), "restore")
        jobs.append(job["rows"])
    return hashes, jobs, abs(float(norms[1] / norms[0]) - 1), parts


def sign(a, b):
    # True in a, false in b is evidence in the predicted direction.
    pos = int((a & ~b).sum())
    neg = int((~a & b).sum())
    n = pos + neg
    prob = sum(comb(n, k) for k in range(pos, n + 1)) / (2**n)
    return {"for": pos, "against": neg, "p": prob, "pass": prob < LIMIT}


def score(jobs, panel, frame):
    idx = panel * 3 + d.FRAMES.index(frame)
    words = d.pairs()[panel * 96 : panel * 96 + 96]
    flip = np.array([a[-1] != "J" for a, b in words])

    def get(key):
        v = np.asarray(
            [
                [
                    job[idx]["distance"][a]
                    if key == "distance"
                    else job[idx]["scores"][a][key]
                    for a in d.ARMS
                ]
                for job in jobs
            ]
        )
        # Worker-strided pairs -> [96, arm, J/K, feature].
        v = (
            v.reshape(3, len(d.ARMS), 32, 2, -1)
            .transpose(2, 0, 1, 3, 4)
            .reshape(96, len(d.ARMS), 2, -1)
        )
        v[flip] = v[flip, :, ::-1]
        return v

    letters, ids, values, distance = map(get, ("letters", "top", "values", "distance"))
    tgt = np.array(
        [[ord(a[0]) - 65] * 2 if frame == "first" else [9, 10] for a, b in words]
    )
    true = np.take_along_axis(letters, tgt[:, None, :, None], -1)[..., 0]
    correct = ids[..., 0] == tgt[:, None, :] + 32
    strict = values[..., 0] > values[..., 1]
    wins = correct & strict
    lead = true - np.where(correct, values[..., 1], values[..., 0])
    check(np.array_equal(lead > 0, wins), "requested lead")
    difference = letters[..., 9] - letters[..., 10]

    def loss(x):
        return x[:, :1] - x

    measures = {"lead": loss(lead), "diff": loss(difference)}
    report = {}
    for i, letter in enumerate("JK"):
        count = wins[:, 0, i].reshape(4, 24).sum(1)
        means = lead[:, 0, i].reshape(4, 24).mean(1)
        outcomes = {}
        for arm, k in I.items():
            outcomes[arm] = {
                "correct": int(wins[:, k, i].sum()),
                "ties": int((~strict[:, k, i]).sum()),
                "lost": int((wins[:, 0, i] & ~wins[:, k, i]).sum()),
                "gained": int((~wins[:, 0, i] & wins[:, k, i]).sum()),
                "gap": float(lead[:, k, i].mean()),
                "motion": float(distance[:, k, i].mean()),
                **{key: float(x[:, k, i].mean()) for key, x in measures.items()},
            }
        report[letter] = {
            "blocks": count.tolist(),
            "lead": means.tolist(),
            "eligible": bool(
                count.sum() >= 80 and count.min() >= 17 and means.min() > 0
            ),
            "outcomes": outcomes,
        }
    return report, wins, measures


def test_pair(cell, first, mismatch):
    report, wins, m = cell
    terms = {}

    def add(tag, x):
        terms[tag + ".margin"] = (x, 0)

    for name, data in m.items():
        j = data[:, :, 0]
        for key, control in [
            ("cut", "matched"),
            ("gate", "gate_ctl"),
            ("up", "up_ctl"),
            ("both", "both_ctl"),
        ]:
            add(key + "." + name, j[:, I[key]])
            add(key + "." + name + "_control", j[:, I[key]] - j[:, I[control]])
        for key, other in [("gate", "up"), ("up", "gate")]:
            raw = j[:, I[key]] - j[:, I[other]]
            add(key + "_larger." + name, raw)
            add(
                key + "_larger." + name + "_control",
                raw - j[:, I[key + "_ctl"]] + j[:, I[other + "_ctl"]],
            )
    letter = m["lead"][:, :, 0] - m["lead"][:, :, 1]
    cue = m["diff"][:, :, 0] - first[2]["diff"][:, :, 0]
    for tag, z in [("selective", letter), ("role", cue)]:
        add(tag + ".raw", z[:, I["cut"]])
        add(tag + ".control", z[:, I["cut"]] - z[:, I["matched"]])
    check(len(terms) == 28 and 4 * (len(terms) + 3) <= 256, "test count")
    tests = trio_stats.evaluate(terms, family=256)
    clean = wins[:, 0]
    changed = wins[:, I["cut"]]
    shared = clean.all(1)
    exact = {
        "clean": sign(clean[:, 0], changed[:, 0]),
        "matched": sign(wins[:, I["matched"], 0], changed[:, 0]),
        "selective": sign(shared & ~changed[:, 0], shared & ~changed[:, 1]),
    }
    eligible = all(r["eligible"] for r in report.values()) and mismatch <= 0.03
    first_ok = all(r["eligible"] for r in first[0].values())
    verdict = {
        tag: eligible
        and (tag != "role" or first_ok)
        and all(t["pass"] for k, t in tests.items() if k.startswith(tag + "."))
        for tag in (
            "cut",
            "selective",
            "role",
            "gate",
            "up",
            "both",
            "gate_larger",
            "up_larger",
        )
    }
    verdict["strict"] = eligible and all(t["pass"] for t in exact.values())
    return {"tests": tests, "exact": exact, "verdict": verdict}


def main(root=d.ROOT):
    hashes, jobs, err, parts = load(root)
    groups = {}
    for i, label in enumerate("AB"):
        cells = {f: score(jobs, i, f) for f in d.FRAMES}
        groups[label] = {
            f: {
                "endings": c[0],
                **(test_pair(c, cells["first"], err) if f != "first" else {}),
            }
            for f, c in cells.items()
        }
    out = {}
    for f in d.FRAMES[:2]:
        out[f] = {
            k: all(x[f]["verdict"][k] for x in groups.values())
            for k in groups["A"][f]["verdict"]
        }
    return {
        "spec": d.spec(),
        "hashes": hashes,
        "weight_mismatch": err,
        "parts": parts,
        "groups": groups,
        "replicated": out,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
