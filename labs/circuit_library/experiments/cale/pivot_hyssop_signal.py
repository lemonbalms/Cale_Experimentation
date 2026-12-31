"""Post hoc signed alignment and complement audit of the upstream projection."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_hyssop as p
from experiments.cale.causal_stats import check


def projections(row):
    a = np.column_stack([np.zeros(64), *[row["alpha"][str(k)] for k in range(1, 8)]])
    check(a.shape == (64, 8) and np.isfinite(a).all(), "signed operands")
    return a


def complement(fwd, rev):
    # Interchanging the questions complements every operand mask before
    # changing the origin. Test the identity even for tiny displacements.
    error = np.abs(fwd - fwd[:, 7, None] - rev[:, ::-1]).max()
    check(error < 1e-9, "inconsistent opposite-cue decomposition")
    return float(error)


def align(panel):
    # Shape is independent stem x repeated placements and wordings x vertex.
    # The opposite direction is an exact complement, never another sample.
    check(panel.ndim == 3 and panel.shape[-1] == 8, "operand grid")
    x = panel[..., 7]
    denom = (x * x).sum()
    check(denom > 0, "constant projection")
    out = {}
    for term, k in p.BITS.items():
        a, b = panel[..., k], x - panel[..., 7 - k]
        out[term] = {
            "put": float((a * x).sum() / denom),
            "drop": float((b * x).sum() / denom),
            "put_rms_ratio": float(np.sqrt((a * a).sum() / denom)),
            "drop_rms_ratio": float(np.sqrt((b * b).sum() / denom)),
        }
    interaction = x - panel[..., 1] - panel[..., 6]
    out["interaction_rms_ratio"] = float(np.sqrt((interaction**2).sum() / denom))
    return out


def main(root=p.ROOT):
    data = json.loads((root / "pivot-hyssop.json").read_bytes())
    seen = []
    max_error = 0.0
    for j in range(3):
        name = f"pivot-613/trace-{j}.json"
        raw = (root / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == data["hashes"][name], "trace")
        panels = np.stack([projections(row) for row in json.loads(raw)["rows"]])
        check(panels.shape == (24, 64, 8), "panel count")
        for i in range(0, 24, 2):
            max_error = max(max_error, complement(panels[i], panels[i + 1]))
        seen.append(panels[::2].reshape(2, 3, 2, 32, 2, 8))
    # panel, context, local stem, worker, wording, placement, mask
    merged = np.stack(seen).transpose(1, 2, 4, 0, 3, 5, 6).reshape(2, 3, 96, 4, 8)
    out = {}
    for i, name in enumerate(p.CONTEXTS):
        both = merged[:, i]
        out[name] = {str(k + 1): align(group) for k, group in enumerate(both)}
        out[name]["both"] = align(both.reshape(192, 4, 8))
    return {"max_complement_error": max_error, "terms": out}


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, sort_keys=True, indent=2))
