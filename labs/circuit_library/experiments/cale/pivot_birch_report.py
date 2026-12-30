"""Fit a single fixed gate and up edit pair using archived inputs only."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_birch as p
from experiments.cale import pivot_grove_data as d
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def validate(v, i):
    scan = i in p.SCAN
    fields = {"scores", "cross"}
    if scan:
        fields.update(("native", "changed", "weights"))
        for name in ("native", "changed"):
            d.numbers(v[name]["x"], (64, 2048))
            x = d.numbers(v[name]["channel"], (64, 4))
            gate, up, act, middle = x.T
            check(
                np.allclose(gate / (1 + np.exp(-gate)), act, rtol=0.005, atol=1e-8)
                and np.allclose(act * up, middle, rtol=0.005, atol=1e-8),
                "SiLU and product",
            )
    check(
        set(v) == fields
        and tuple(v["scores"]) == p.ARMS
        and tuple(v["cross"]) == p.SOURCES,
        "capture inventory",
    )
    for k, r in v["cross"].items():
        check(
            tuple(r)
            == (("15", "dropT1", "keepT1") if scan and k == "core" else ("15",)),
            "replay inventory",
        )


def inputs(root):
    intake = d.old.d.intake
    jobs, meta = intake.load(root, p, "birch", 440, validate)
    h = root / "pivot-hazel.json"
    check(hashlib.sha256(h.read_bytes()).hexdigest() == p.CALIBRATION, "archive report")
    intake.shared(root, meta, jobs, p.old, "hazel", 437, p.ARMS)
    weights, groups = p.old.selection(root)
    check(groups["T1"] == [p.TARGET], "index")
    data = []
    for j, job in enumerate(jobs):
        rows = preflight.read(root / f"pivot-437/hazel-{j}.json")["rows"]
        labels = [
            1 if w[-1] == "C" else -1
            for pair in p.pairs()[96 + j : 192 : 3]
            for w in pair
        ]
        for i, v in enumerate(job):
            check(
                all(
                    y == rows[i]["cross"][k][arm]
                    for k, z in v["cross"].items()
                    for arm, y in z.items()
                ),
                "archive agreement",
            )
            if i in p.SCAN:
                check(weights == v["weights"], "verified checkpoint")
                a, b = v["native"], v["changed"]
                data.append([a["x"], b["x"], a["channel"], b["channel"], labels])
    x, y, l, r, sign = [np.concatenate(v) for v in zip(*data, strict=True)]
    check(
        x.shape == y.shape == (768, 2048) and (sign == 1).sum() == 384, "paired sample"
    )
    return (x, y - x, (r - l)[:, :2], sign), {
        **meta,
        "weights": weights,
        "spec": p.spec(),
    }


def rms(z):
    return np.sqrt(np.mean(z**2, axis=0))


def fit(x, dx, dz, sign):
    # Row-space projection is independent of the signs of singular vectors.
    _, s, v = np.linalg.svd(x, full_matrices=False)
    v = v[s > max(s) * 1e-10]

    def residual(q):
        return q - (q @ v.T) @ v

    def unit(q):
        norm = np.linalg.norm(q)
        check(norm > 1e-9, "missing direction")
        return q / norm

    u = unit(sign @ dx)
    a = unit(residual(u))
    r = a.reshape(-1, 2)
    perpendicular = residual(np.stack((r[:, 1], -r[:, 0]), axis=1).flatten())
    c = unit(perpendicular - (perpendicular @ a) * a)
    check(abs(c @ u) < 1e-8 and abs(c @ a) < 1e-8, "null orientation")

    def slope(q):
        t = dx @ q
        check(t @ t > 1e-10, "zero response")
        return -(t @ dz) / (t @ t)

    t = slope(a)
    vectors = {
        "plain": np.outer(slope(u), u),
        "shield": np.outer(t, a),
        "plus": np.outer(t, c),
        "minus": np.outer(-t, c),
    }
    values = {k: np.round(z, 8) + 0.0 for k, z in vectors.items()}

    def summary(z):
        return {
            "size": np.linalg.norm(z, axis=1),
            "native": rms(x @ z.T),
            "error": rms(dz + dx @ z.T),
        }

    def small(y):
        return (np.round(y, 8) + 0.0).tolist()

    return {
        "rank": len(v),
        "cosine": round(float(a @ u), 8),
        "before": small(rms(dz)),
        "edits": {k: z.tolist() for k, z in values.items()},
        "diagnostics": {
            k: {j: small(v) for j, v in summary(z).items()} for k, z in values.items()
        },
    }


def main(root=p.ROOT):
    data, meta = inputs(root)
    return {**meta, **fit(*data)}


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
