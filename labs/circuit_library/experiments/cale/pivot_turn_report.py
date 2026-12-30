"""Sensitivity analysis with frozen target outcomes and two new source controls."""

import json

import numpy as np

from experiments.cale import pivot_port_report as original
from experiments.cale import pivot_turn as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check

f = original.f


def check_row(row, ref):
    f.validate(row, p.port)
    for field in ("scores", "movement", "matches"):
        for key, value in ref[field].items():
            if not key.startswith("other"):
                check(row[field][key] == value, "changed primary measurement")
    sq, dot = f.r.numbers(row["reflection"], (64, 2)).T
    lengths = f.r.numbers(row["dose"], (64, 2), True)
    den = lengths.prod(1)
    check(
        np.array_equal(lengths[:, 0], np.array(ref["dose"])[:, 0])
        and np.allclose(sq, lengths[:, 0] ** 2, rtol=1e-10, atol=0)
        and (abs(dot) <= den * (1 + 1e-10)).all(),
        "control geometry",
    )


def load(root):
    check(preflight.read(root / "pivot-turn-inputs.json") == p.spec(), "manifest")
    hashes, _, refs = original.load(root)
    jobs = {s: [] for s in p.SIDES}
    for j in range(3):
        ref = preflight.read(root / f"pivot-386/port-{j}.json")
        data = f.r.screen.raw.read(root / f"pivot-387/turn-{j}.json", hashes)
        check(
            all(data[k] == v for k, v in ref.items() if k != "rows")
            and data["control_spec"] == p.spec()
            and data["reference"] == hashes[f"pivot-386/port-{j}.json"]
            and len(data["rows"]) == 6,
            "same workers",
        )
        for record, origin in zip(data["rows"], refs[j], strict=True):
            check(set(record) == set(p.SIDES), "two signs")
            for row in record.values():
                check_row(row, origin)
        for side in p.SIDES:
            jobs[side].append([row[side] for row in data["rows"]])
    return hashes, jobs


def controls(jobs, idx):
    rows = [job[idx] for job in jobs]
    lengths = np.concatenate([np.asarray(row["dose"])[:48] for row in rows])
    dot = np.concatenate([np.asarray(row["reflection"])[:48, 1] for row in rows])
    cos = dot / lengths.prod(1)
    err = abs(lengths[:, 1] / lengths[:, 0] - 1)
    check(cos.shape == err.shape == (144,), "novel subjects")
    return {
        "max_cosine": float(abs(cos).max()),
        "max_error": float(err.max()),
        "violations": int(((abs(cos) > 0.03) | (err > 0.03)).sum()),
    }


def main(root=p.ROOT):
    hashes, jobs = load(root)
    results = {}
    valid = True
    for side in p.SIDES:
        groups = {}
        for i, label in enumerate(p.port.PANELS):
            cells = {}
            for k, frame in enumerate(p.port.FRAMES):
                c = f.cell(jobs[side], i, frame, study=p.port, n=p.port.N)
                z = controls(jobs[side], i * 3 + k)
                check(z["max_error"] == c[0]["max_error"], "source lengths")
                valid = valid and not z["violations"]
                c[0].update(z)
                cells[frame] = c
            groups[label] = {}
            for frame, c in cells.items():
                result = (
                    {}
                    if frame == "first"
                    else f.analyze(c, cells["first"], strata=3, family=p.FAMILY)
                )
                groups[label][frame] = {**c[0], **result}
        results[side] = groups
    verdicts = [
        t[f]["verdict"]
        for group in results.values()
        for t in group.values()
        for f in p.port.FRAMES[:2]
    ]
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "geometry": valid,
        "same_subjects": True,
        "groups": results,
        "sensitivity": {k: valid and all(x[k] for x in verdicts) for k in verdicts[0]},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
