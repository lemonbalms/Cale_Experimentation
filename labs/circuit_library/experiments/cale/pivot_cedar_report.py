"""Constrain the mean and penalize item-level drift before any new model run."""

import base64
import hashlib
import json

import numpy as np

from experiments.cale import pivot_cedar as p
from experiments.cale import pivot_ribbon_report as intake
from experiments.cale.causal_stats import check


def unpack(row):
    raw = base64.b64decode(row["clean"], validate=True)
    check(
        len(raw) == 64 * 2048 * 2 and hashlib.sha256(raw).hexdigest() == row["digest"],
        "BF16 archive",
    )
    x = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    check(np.isfinite(x).all(), "nonfinite")
    return x.reshape(64, 2048).astype(np.float64)


def validate(row, i):
    check(
        set(row) == {"clean", "digest", "sums", "head"}
        and intake.s.r.base.r.digest(row["head"])
        and list(row["sums"]) == (["live", "held"] if i % 2 else []),
        "calibration record",
    )
    for v in row["sums"].values():
        intake.s.r.base.r.numbers(v, (2048,))


def data(root):
    jobs, meta = intake.load(root, p, "cedar", 426, validate)
    heads = {v["head"] for job in jobs for v in job}
    check(len(heads) == 1, "fixed head")
    meta["head"] = heads.pop()
    for idx, (n, name) in enumerate(((418, "ribbon"), (419, "iris"))):
        for j in range(3):
            key = f"pivot-{n}/{name}-{j}.json"
            doc = intake.s.r.base.r.screen.raw.read(root / key, meta["hashes"])
            check(
                meta["hashes"][key] == p.HASHES[idx][j]
                and meta["tokens"][j] == doc["tokens"],
                "source identity",
            )
    means = []
    inputs = []
    signal = {k: np.zeros((3, 2048)) for k in ("live", "held")}
    for i in range(24):
        x = np.vstack([unpack(job[i]) for job in jobs])
        orient = np.concatenate([p.signs(i, j) for j in range(3)])
        check(x.shape == (192, 2048) and (orient == 1).sum() == 96, "balance")
        means.extend(x[orient == k].mean(0) for k in (1, -1))
        inputs.append(x)
        if i % 2:
            for k, values in signal.items():
                values[i // 8] += (
                    orient @ x - sum(np.array(job[i]["sums"][k]) for job in jobs)
                ) / 768
    return np.vstack(inputs), np.stack(means), signal, meta


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    check((norm > 1e-8).all(), "degenerate direction")
    return v / norm


def fit(x, means, target):
    q, r = np.linalg.qr(means.T, mode="reduced")
    check(np.min(np.abs(np.diag(r))) > 1e-7 and q.shape == means.T.shape, "mean rank")

    def remove(y):
        return y - (y @ q) @ q.T

    clean = remove(x)
    cov = clean.T @ clean / len(x)
    rhs = remove(target)
    axes = {}
    for key, penalty in p.METHODS.items():
        if penalty is None:
            raw = rhs
        else:
            operator = cov + penalty * np.eye(cov.shape[0])
            raw = np.linalg.solve(operator, rhs.T).T
            check(abs(raw @ operator - rhs).max() < 1e-8, "linear solve")
        axes[key] = unit(remove(raw))
    basis, r = np.linalg.qr(np.vstack([means, *axes.values()]).T, mode="reduced")
    check(
        abs(np.diag(r)).min() > 1e-7
        and basis.shape[1] == len(means) + sum(map(len, axes.values())),
        "control rank",
    )
    controls = {}
    for k, v in axes.items():
        rot = v.reshape(len(v), -1, 2)[:, :, ::-1].copy()
        rot[:, :, 1] *= -1
        rot = rot.reshape(v.shape)
        controls[k] = unit(rot - (rot @ basis) @ basis.T)
        check(
            abs(v @ means.T).max() < 1e-8 and abs(controls[k] @ basis).max() < 1e-8,
            "orthogonal control",
        )
    return axes, controls


def main(root=p.ROOT):
    x, means, signal, meta = data(root)
    axes, controls = fit(x, means, (signal["live"] + signal["held"]) / 2)
    result = {}
    for key, v in axes.items():
        diag = {}
        for i, pair in enumerate(p.PANELS):
            z = x[i * 1536 : (i + 1) * 1536]
            diag[pair] = {
                "clean_rms": round(
                    float(np.mean((2 * p.RADIUS * (z @ v[i])) ** 2) ** 0.5), 7
                ),
                "all_rms": round(
                    float(np.mean((2 * p.RADIUS * (x @ v[i])) ** 2) ** 0.5), 7
                ),
                **{
                    k: round(float(2 * p.RADIUS * (s[i] @ v[i])), 7)
                    for k, s in signal.items()
                },
            }
        result[key] = {
            "axes": v.round(9).tolist(),
            "controls": controls[key].round(9).tolist(),
            "diagnostic": diag,
        }
    return {
        **meta,
        "spec": p.spec(),
        "radius": p.RADIUS,
        "rank": len(means),
        "directions": result,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
