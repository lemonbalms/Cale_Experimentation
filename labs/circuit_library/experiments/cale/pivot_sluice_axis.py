"""Diagnostic only: does one signed vector fit an unseen block of raw head changes?"""

import json

import numpy as np

from experiments.cale import pivot_sluice_verify as verify
from experiments.cale.causal_stats import check


def orient(jobs):
    """Pair wordings in-place, then pool all jobs, contexts, panels and cues."""
    # Do not pair flat neighbors. In the row order the question changes fastest.
    x = np.asarray([[r["signal"]["delta"] for r in j["rows"]] for j in jobs], float)
    check(x.shape == (3, 32, 64, 256) and np.isfinite(x).all(), "records")
    z = x.reshape(3, 2, 2, 2, 2, 2, 64, 256)
    # N=list has J from sequence. For N=sequence the edit is in the other direction.
    z[:, :, :, :, 1] *= -1
    return z.transpose(2, 1, 0, 3, 4, 5, 6, 7).reshape(2, 2, 1536, 256)


def measure(x, vector):
    """Squared changes are measured from zero. No target score is used."""
    den = (x * x).sum()
    sq = vector @ vector
    check(sq > 0 and den > 0, "nonzero reference")
    dot = x @ vector
    # This oracle can adjust the amplitude (including sign) for each test input.
    oracle = (dot * dot).sum() / (den * sq)
    return {
        "aligned": int((dot > 0).sum()),
        "n": len(x),
        "constant": float(1 - ((x - vector) ** 2).sum() / den),
        "projection": float(oracle),
        "rotated": float(1 - ((x - np.roll(vector, 31)) ** 2).sum() / den),
        "opposite": float(1 - ((x + vector) ** 2).sum() / den),
    }


def compare(z):
    check(z.ndim == 4 and z.shape[:2] == (2, 2) and np.isfinite(z).all(), "folds")
    u, v = z.mean(axis=(1, 2))
    norms = np.linalg.norm(u) * np.linalg.norm(v)
    check(norms > 0, "zero training direction")
    return {
        "meanCosine": float(u @ v / norms),
        "heldOut": [
            [measure(x, vector) for x in contexts]
            for contexts, vector in zip(z, (v, u), strict=True)
        ],
    }


def run(root):
    manifest = json.loads((root / "pivot-sluice.json").read_bytes())
    runs = [verify.validate(root, j) for j in range(3)]
    check([h for _, h in runs] == manifest["sources"], "mismatched runs")
    return compare(orient([job for job, _ in runs]))


if __name__ == "__main__":
    print(json.dumps(run(verify.p.ROOT), sort_keys=True, allow_nan=False))
