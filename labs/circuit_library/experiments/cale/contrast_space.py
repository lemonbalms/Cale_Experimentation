"""Train a letter-contrast basis from one split, then apply it without test labels."""

import hashlib
from pathlib import Path

import numpy as np

from experiments.cale import contrast_plan as m
from experiments.cale import l38_plan as p
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
SITES = ("r", "v")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_hashes(pieces):
    """Row commitments include full, projected, ablated and control operands."""
    arrays = [
        np.asarray(pieces[k][name], dtype="<f4")
        for k in SITES
        for name in sorted(pieces[k])
    ]
    return [
        hashlib.sha256(b"".join(a.tobytes() for a in row)).hexdigest()
        for row in zip(*arrays, strict=True)
    ]


def arrays(folder, seed, rows):
    records = {}
    for j in range(3):
        path = folder / f"sites-{j}.npz"
        with np.load(path, allow_pickle=False) as z:
            check(str(z["rules"]) == m.SIGNED[seed], "operand rules")
            keys = z["ids"].tolist()
            check(
                set(keys) == {r["id"] for r in rows if r["block"] % 3 == j}
                and len(keys) == 128,
                "operand IDs",
            )
            for k in (*SITES, *p.DONORS):
                v = z[k]
                check(
                    v.dtype == np.float32
                    and v.ndim == 2
                    and len(v) == len(keys)
                    and np.isfinite(v).all(),
                    "bad site",
                )
                records.setdefault(k, {}).update(zip(keys, v, strict=True))
    return {k: np.stack([vv[r["id"]] for r in rows]) for k, vv in records.items()}


def basis(y, deltas):
    """Each contrast uses receiver minus donor. Opposite orientations are balanced."""
    idx = np.arange(len(y))
    check(
        all(np.array_equal(y[idx ^ i], y[idx ^ 1]) for i in (1, 2))
        and np.all(y != y[idx ^ 1]),
        "labels",
    )
    common = sum(deltas) / 2
    centroids = np.stack([common[y == i].mean(0) for i in range(4)])
    centroids -= centroids.mean(0)
    main = np.stack(
        [
            d[~(idx & i).astype(bool)].mean(0)
            for d, i in zip(deltas, (1, 2), strict=True)
        ]
    )
    a = np.vstack([centroids[:3], main])
    check(np.linalg.matrix_rank(a) == 5, "degenerate basis")
    q = np.linalg.qr(a.T, mode="reduced")[0].T
    check(np.allclose(q @ q.T, np.eye(5), rtol=0, atol=1e-10), "basis")
    return q[:3], q[3:], centroids


def train(rows, data):
    check(rows == p.generate(m.TRAIN), "discovery only")
    y = np.array([p.prior.prev.axes(r)["label"] for r in rows])
    a = {}
    for k in SITES:
        x = data[k].astype(float)
        ds = [
            x - (x[np.arange(len(x)) ^ i] if k == "r" else data[d])
            for d, i in list(p.DONORS.items())[:2]
        ]
        a[k], a[k + "_main"], a[k + "_centers"] = basis(y, ds)
    return a


def bf16(a):
    """Single round to nearest even BF16 from double via the adjacent F32 candidates."""
    x = np.asarray(a, dtype=np.float64)
    nearest = x.astype(np.float32)
    bits = nearest.view(np.uint32)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)
    # Correct F32 ties when the double precision value is not a tie.
    ties = (bits & 65535) == 32768
    if ties.any():
        lo = (bits[ties] & 0xFFFF0000).view(np.float32)
        hi = ((bits[ties] & 0xFFFF0000) + 65536).view(np.float32)
        closer = np.abs(x[ties]) > np.abs(nearest[ties])
        use = np.where(closer, hi, lo)
        rounded[ties] = np.where(x[ties] == nearest[ties], rounded[ties], use)
    check(np.isfinite(rounded).all(), "non-finite BF16")
    return rounded


def project(x, q):
    return x @ q.T @ q


def parts(rows, data, a, d):
    idx = np.arange(len(rows)) ^ p.DONORS[d]
    unused = np.array(
        [[j for j, b in enumerate(r["candidate"]) if not b] for r in rows]
    )
    result = {}
    diag = {}
    for k in SITES:
        x = data[k].astype(float)
        target = data[k][idx] if k == "r" else data[d]
        delta = target - x
        piece = project(delta, a[k])
        main = project(delta, a[k + "_main"])
        centers = a[k + "_centers"]
        contrast = centers[unused[:, 0]] - centers[unused[:, 1]]
        length = lambda v: np.linalg.norm(v, axis=1, keepdims=True)
        check((length(contrast) > 0).all(), "no control direction")
        unrelated = contrast * (length(piece) / length(contrast))
        check(np.allclose(length(unrelated), length(piece)), "control size")
        z = {
            "start": data[k],
            "full": target,
            "part": bf16(x + piece),
            "rest": bf16(target - piece),
            "other": bf16(x + unrelated),
            "nuisance": bf16(x + main),
        }
        check(
            np.array_equal(bf16((x + piece) + (delta - piece)), target),
            "reconstruction",
        )
        result[k] = z
        diag[k] = {
            name: length(z[name] - x).ravel()
            for name in ("full", "part", "nuisance", "other")
        }
        diag[k]["fraction"] = (
            length(piece) / np.maximum(length(delta), 1e-30)
        ).ravel() ** 2
        diag[k]["rounding"] = length(z["part"] - x - piece).ravel()
    return result, diag


def assignment(key):
    return {
        "base": ("start", "start"),
        "r": ("part", "start"),
        "v": ("start", "part"),
        "both": ("part", "part"),
        "other": ("other", "other"),
        "nuisance": ("nuisance", "nuisance"),
        "rv": ("full", "full"),
        "pair": ("full", "full"),
        "minus": ("rest", "rest"),
        "cut": ("rest", "rest"),
        "without_r": ("rest", "full"),
        "without_v": ("full", "rest"),
    }[m.LATE.get(key, key)]


def load_basis(folder):
    with np.load(folder / "basis.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    folder = ROOT / m.SEEDS[m.TRAIN]
    rows = p.generate(p.verify(m, folder))
    data = arrays(folder, m.TRAIN, rows)
    a = train(rows, data)
    with (folder / "basis.npz").open("xb") as f:
        np.savez(f, **a)
    print("basis", sha(folder / "basis.npz"))
    for k in SITES:
        print(k, a[k].shape)
    for d in p.DONORS:
        _, stats = parts(rows, data, a, d)
        print(d, [(k, float(stats[k]["fraction"].mean())) for k in SITES])


if __name__ == "__main__":
    main()
