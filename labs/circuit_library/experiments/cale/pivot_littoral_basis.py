"""Exploratory within-head reconstruction, kept separate from the 658 test family.

With the final query fixed and no K/V cache, write a different basis vector
into V at each input position. Each output coordinate then measures one
attention weight at the selected Q and K. Check that the weights predict
native signed interactions rather than assuming linearity after BF16 rounding.
"""

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_littoral as p
from experiments.cale.causal_stats import check

POSITIONS = tuple(range(23, 64))
KEYS = tuple(p.SITES)
READS = ("pre", "post")
PLAN = {
    "study": 663,
    "parent": lab_plan.digest(p.PLAN),
    "positions": POSITIONS,
    "keys": KEYS,
    "heads": p.HEADS,
    "stages": READS,
    "scope": "Descriptive screen on the same question pairs as 658. No changes to primary tests or interpretation as independent replication. No final logits from a local projection.",
    "basis": "For each registered K and both Q states, put a 64-vector identity in V inside each KV group. Gate fully open. Verify a permuted duplicate, non-negativity, support, mass and exact natural undo. Derive each position contribution as the Q by K difference in attention probability times the signed projected difference of raw V. Check all 110 original K/V settings against the measured interactions at the recipient gate before and after sigmoid multiplication.",
    "individual": "Test all 41 positions at or after the cue. At original gate measure K-only, V-only and joint J for insertion and total minus complementary J for removal. Compare direct single-V interventions to reconstructed contributions. Reproduce natural and exchanged anchor projections, plus the registered singleton edits. Report mean absolute reconstruction error divided by mean absolute observed interaction. Never select on the second block for first-block ranks.",
    "ranking": "Per head and stage on BX/XB block 1, order sites by the weaker of the mean insertion and restoration. Break ties by lower position. Carry the selected position to block 2 and both other panels without reselection. Report negative scores and whether it exceeds half of the whole in each condition. Full path, necessity and storage require new evidence.",
}


def delta(weights):
    """Q0 - Q1 at the changed key, minus the same quantity at the original key."""
    check(
        weights.shape[-3:] == (len(KEYS), 2, 64) and np.isfinite(weights).all(),
        "weights",
    )
    check(weights.min() >= 0 and np.abs(weights.sum(-1) - 1).max() <= 0.005, "mass")
    diff = weights[..., 0, :] - weights[..., 1, :]
    return diff - diff[..., KEYS.index("none"), None, :]


def predict(weights, values):
    """Inputs are ...,K,Q,position and ...,stage,position. No across-item averaging."""
    change = delta(weights)
    check(
        values.shape == change.shape[:-2] + (2, 64) and np.isfinite(values).all(),
        "values",
    )
    return values[..., None, :] * change[..., None, :, :]


def regions(terms):
    check(terms.shape[-3:] == (2, len(KEYS), 64), "layout")
    return np.stack(
        [terms[..., KEYS.index(k), :][..., p.SITES[v]].sum(-1) for k, v in p.PAIRS],
        axis=-1,
    )


def errors(estimate, observed):
    check(
        estimate.shape == observed.shape
        and np.isfinite(estimate).all()
        and np.isfinite(observed).all(),
        "pairs",
    )
    residual = estimate - observed
    scale = float(np.abs(observed).mean())
    mae = float(np.abs(residual).mean())
    return {
        "predicted": float(estimate.mean()),
        "observed": float(observed.mean()),
        "mae": mae,
        "scale": scale,
        "relative": mae / scale if scale else None,
        "max": float(np.abs(residual).max()),
    }


def ranking(d):
    """Conditions by items by insertion/restoration by site. Use the first block only."""
    check(d.shape == (16, 96, 2, len(POSITIONS)) and np.isfinite(d).all(), "placement")
    weak = np.min(d[:8].mean((0, 1)), axis=0)
    return [POSITIONS[i] for i in np.argsort(-weak, kind="stable")]
