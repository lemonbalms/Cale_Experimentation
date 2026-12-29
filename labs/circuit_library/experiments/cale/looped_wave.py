"""Compare the four seed weights with independent directed BFS on all 30x30 test mazes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.cale import looped_edits as edits
from experiments.cale import looped_full as test


def bfs(q, rule, side=30):
    a = edits.reference([test.d.CHARS.index(x) for x in q], rule, side)
    return "".join(test.d.CHARS[x] for x in a)


def digest(vals):
    return hashlib.sha256("".join(vals).encode()).hexdigest()


def audit(root):
    net = edits.m.read(root / "maze.npz")
    qs, labels = test.records(root)
    original = json.loads(Path(__file__).with_name("looped-full.json").read_text())
    if (
        original["outputs_sha256"] != digest(labels)
        or original["weights_sha256"] != edits.m.SHA256
    ):
        raise ValueError("prior output mismatch")
    before = [bfs(q, "base") for q in qs]
    expected = [bfs(q, "from_start") for q in qs]
    if before != labels:
        raise ValueError("reference differs from original")
    changed = [
        i for i, (a, b) in enumerate(zip(before, expected, strict=True)) if a != b
    ]
    key, x = edits.edit(net, "from_start")
    edited = net | {key: x}
    actual = []
    stable = []
    for i in range(0, len(qs), 50):
        predictions, steps = test.d.solve(edited, qs[i : i + 50], 30)
        actual.extend(predictions)
        stable.extend(steps)
        print("edited", len(actual), file=sys.stderr, flush=True)
    if (
        actual != expected
        or not all(stable)
        or not all(test.shortest(q, y, 30) for q, y in zip(qs, actual, strict=True))
    ):
        raise ValueError("new rule mismatch")
    x[:] = net[key]
    np.testing.assert_array_equal(x, net[key])
    # Restore every input with a predicted change plus an equally sized unchanged group in file order.
    untouched = [i for i in range(len(qs)) if i not in changed][: len(changed)]
    restore = changed + untouched
    for i in range(0, len(restore), 50):
        ids = restore[i : i + 50]
        answers, _ = test.d.solve(edited, [qs[j] for j in ids], 30)
        if answers != [labels[j] for j in ids]:
            raise ValueError("restore mismatch")
    return {
        "dataset_sha256": test.SOURCE,
        "weights_sha256": edits.m.SHA256,
        "output_original": digest(before),
        "output_edited": digest(actual),
        "exact_new_rule": len(actual),
        "predicted_changes": changed,
        "actual_changes": [i for i, y in enumerate(actual) if labels[i] != y],
        "restore_changed": len(changed),
        "restore_unchanged": len(untouched),
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
