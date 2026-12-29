"""Frozen discovery-only ridge readout. Its test input ends before either MLP."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import contrast_plan as m
from experiments.cale import contrast_space as s
from experiments.cale import l38_plan as p
from experiments.cale.causal_stats import check


def fit(a, y):
    check(a.ndim == 2 and y.shape == (len(a), 4), "shape")
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    check((sd > 1e-10).all(), "constant model features")
    z = (a - mu) / sd
    target = y - y.mean(1, keepdims=True)
    bias = target.mean(0)
    coeff = np.linalg.solve(
        z.T @ z + 0.001 * len(z) * np.eye(z.shape[1]), z.T @ (target - bias)
    )
    return {
        k: v.tolist()
        for k, v in {"mu": mu, "sd": sd, "bias": bias, "coeff": coeff}.items()
    }


def predict(model, a):
    return (a - model["mu"]) / model["sd"] @ model["coeff"] + model["bias"]


def design(seed, basis):
    folder = s.ROOT / m.SEEDS[seed]
    check(p.verify(m, folder) == seed, "wrong design")
    rows = p.generate(seed)
    data = s.arrays(folder, seed, rows)
    native = np.hstack([data[k] @ basis[k].T for k in s.SITES])
    out = {"base": np.hstack([native, native])}
    commitments = {}
    for d, i in p.DONORS.items():
        z, _ = s.parts(rows, data, basis, d)
        commitments[d] = s.patch_hashes(z)
        local = {
            k: {t: u @ basis[k].T for t, u in vals.items()} for k, vals in z.items()
        }
        for key in m.TERMS:
            left, right = s.assignment(key)
            source = native[np.arange(len(rows)) ^ i] if key in m.LATE else native
            out[d + "_" + key] = np.hstack(
                [local["r"][left], local["v"][right], source]
            )
    return out, commitments


def manifest(root):
    train = root / m.SEEDS[m.TRAIN]
    return {
        "basis": s.sha(train / "basis.npz"),
        "train": [
            s.sha(train / f"{k}-{j}.json") for k in ("plain", "run") for j in range(3)
        ],
        "sites": {
            str(seed): [s.sha(root / d / f"sites-{j}.npz") for j in range(3)]
            for seed, d in m.SEEDS.items()
        },
        "predictions": {
            str(seed): s.sha(root / m.SEEDS[seed] / "forecast.json") for seed in m.TEST
        },
        "model": s.sha(train / "fit.json"),
        "rules": {str(k): v for k, v in m.SIGNED.items()},
        "sources": {
            f: s.sha(Path(__file__).with_name("contrast_" + f + ".py"))
            for f in ("sites", "gpu", "plan", "space", "forecast")
        },
    }


def verify(root):
    record = p.preflight.read(root / m.SEEDS[m.TRAIN] / "seal.json")
    check(record == manifest(root), "prediction seal mismatch")
    return record


def build():
    from experiments.cale import l38_report as c

    folder = s.ROOT / m.SEEDS[m.TRAIN]
    rows, raw, groups, _ = c.read(folder, m)
    basis = s.load_basis(folder)
    expected = s.train(rows, s.arrays(folder, m.TRAIN, rows))
    check(
        all(
            np.allclose(v, expected[k], rtol=1e-9, atol=1e-10) for k, v in basis.items()
        ),
        "basis not reproduced",
    )
    x, digests = design(m.TRAIN, basis)
    check_edits(folder, groups, rows, digests, None)
    inputs = np.vstack(list(x.values()))
    targets = np.vstack([raw[k].reshape(-1, 4) for k in x])
    models = {
        name: fit(inputs[:, :n], targets) for name, n in (("context", 12), ("local", 6))
    }
    models["dimensions"] = [len(inputs), inputs.shape[1]]
    result = {"fit": models}
    for seed in m.TEST:
        x, digests = design(seed, basis)
        record = {"rows": p.lab_plan.digest(p.generate(seed)), "edits": digests}
        for name, n in (("context", 12), ("local", 6)):
            record[name] = {
                k: predict(models[name], value[:, :n]).round(8).tolist()
                for k, value in x.items()
            }
        result[seed] = record
    return result


def check_edits(folder, groups, rows, digests, seal):
    declared = p.lab_plan.digest(seal)
    basis = s.sha(folder.parent / m.SEEDS[m.TRAIN] / "basis.npz")
    sites = [s.sha(folder / f"sites-{j}.npz") for j in range(3)]
    diagnostics = [
        p.preflight.read(folder / f"run-{j}.json")["diagnostics"] for j in range(3)
    ]
    for d, items in groups.items():
        observed = [h for q in items for h in q["info"]["edits"]]
        # Use the real batch order, which need not be the generator's order.
        seen = []
        for j in range(3):
            batches = diagnostics[j]
            for b in batches:
                seen.extend(b["ids"])
                info = b["groups"][d]["info"]
                check(
                    info["seal"] == declared
                    and info["sites"] == sites[j]
                    and info["basis"] == basis,
                    "run identity",
                )
        by_id = dict(zip(seen, observed, strict=True))
        check(
            [by_id[r["id"]] for r in rows] == digests[d],
            "applied operands differ from forecast",
        )


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def seal():
    train = s.ROOT / m.SEEDS[m.TRAIN]
    for seed in m.TEST:
        path = s.ROOT / m.SEEDS[seed]
        check(
            not any(path.glob("plain-*")) and not any(path.glob("run-*")),
            "test already observed",
        )
    z = build()
    write(train / "fit.json", z["fit"])
    for seed in m.TEST:
        write(s.ROOT / m.SEEDS[seed] / "forecast.json", z[seed])
    write(train / "seal.json", manifest(s.ROOT))
    print("sealed", p.lab_plan.digest(verify(s.ROOT)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("verified", p.lab_plan.digest(verify(Path(sys.argv[1]))))
    else:
        seal()
