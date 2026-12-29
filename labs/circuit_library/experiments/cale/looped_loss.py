"""Measure the final readout loss at identical maze states, without training."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import looped_full as full


def cross_entropy(logits, labels):
    # Combine the target with other classes last to preserve tiny losses.
    scores = np.asarray(logits, dtype=np.float64)
    index = np.asarray(labels)[..., None]
    delta = scores - np.take_along_axis(scores, index, axis=-1)
    np.put_along_axis(delta, index, -np.inf, axis=-1)
    return np.logaddexp(0.0, np.logaddexp.reduce(delta, axis=-1))


def audit(root):
    w = full.d.m.read(root / "maze.npz")
    q, labels = full.records(root)
    loops = json.loads(Path(__file__).with_name("looped-full.json").read_text())[
        "first_fixed_loop"
    ]
    loss = {1: [], 20: []}
    for i in range(0, len(q), 50):
        h, fixed = full.d.final_state(w, q[i : i + 50], 30)
        if not all(fixed) or fixed != loops[i : i + 50]:
            raise ValueError("different convergence")
        targets = np.array(
            [[full.d.CHARS.index(c) for c in y] for y in labels[i : i + 50]]
        )
        for scale, values in loss.items():
            logits = h @ (scale * w["out.W"]) + scale * w["out.b"]
            np.testing.assert_array_equal(logits.argmax(-1), targets)
            values.append(cross_entropy(logits, targets))
        print("readout", i + len(fixed), file=sys.stderr, flush=True)
    return {
        "dataset_sha256": full.SOURCE,
        "weights_sha256": full.d.m.SHA256,
        "exact_both": len(q),
        "cells": sum(map(len, q)),
        "mean_cross_entropy_nats": {
            str(scale): float(f"{np.mean(batch):.10g}") for scale, batch in loss.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
