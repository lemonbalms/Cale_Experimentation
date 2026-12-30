"""Select challenge lists using native scores alone, never an intervention result."""

import json
import re

import numpy as np

from experiments.cale import pivot_report as raw
from experiments.cale import pivot_screen as p
from experiments.cale.causal_stats import check


def validate(batch):
    check(
        set(batch) == {"top", "letters", "values"}
        and all(len(a) == 64 for a in batch.values()),
        "batch",
    )
    for j in range(0, 64, 8):
        raw.row("BCDE", {k: v[j : j + 8] for k, v in batch.items()})


def read(root):
    expected = p.frozen()
    hashes = {}
    index = None
    panels = [None] * 240
    for job in range(3):
        data = raw.read(root / f"pivot-366/screen-{job}.json", hashes)
        index = index or data["index"]
        check(
            data["index"] == index
            and re.fullmatch("[a-f0-9]{64}", index)
            and data["job"] == job
            and data["input"] == expected
            and data["batches"] == list(range(job, 240, 3))
            and len(data["scores"]) == 80,
            "screen shard",
        )
        for k, b in zip(data["batches"], data["scores"], strict=True):
            validate(b)
            panels[k] = b
    words = [w for b in p.batches() for w in b]
    ids = np.array([ord(w[-1]) - 33 for w in words])

    def field(k):
        return np.concatenate([a[k] for a in panels])

    top = field("top")
    values = field("values")
    gap = (
        field("letters")[np.arange(len(words)), ids - 32]
        - values[np.arange(len(words)), (top[:, 0] == ids).astype(int)]
    )
    won = top[:, 0] == ids
    ties = values[:, 0] == values[:, 1]
    check(np.array_equal(gap > 0, won & ~ties), "native lead")
    rows = {
        w: {
            "word": w,
            "lead": float(gap[i]),
            "top": top[i].tolist(),
            "tie": bool(ties[i]),
        }
        for i, w in enumerate(words)
    }
    return rows, hashes, index


def choose(groups, rows):
    picks = [
        min((rows[w] for w in ordering), key=lambda r: (r["lead"], r["word"]))
        for ordering in groups
    ]
    return sorted(picks, key=lambda r: (r["lead"], r["word"]))[:96]


def describe(group):
    return {
        "n": len(group),
        "correct": sum(r["lead"] > 0 for r in group),
        "ties": sum(r["tie"] for r in group),
        "strict_errors": sum(r["lead"] < 0 and not r["tie"] for r in group),
        "lead": float(np.mean([r["lead"] for r in group])),
    }


def main(root=p.ROOT):
    rows, hashes, index = read(root)
    paired, screen = p.panels()
    cohorts = {}
    for label, a, b in zip(("A", "B"), paired, screen, strict=True):
        selected = choose(b, rows)
        all_perm = [rows[w] for four in b for w in four]
        failed = {
            tuple(sorted(r["word"][:4]))
            for r in all_perm
            if r["lead"] < 0 and not r["tie"]
        }
        cohorts[label] = {
            "matched": {
                key: describe([rows[w] for g in a for w in g[j]])
                for j, key in enumerate(p.ENDS)
            },
            "screen": describe(all_perm),
            "error_stems": len(failed),
            "selected": describe(selected),
            "cases": selected,
        }
    return {"input": p.frozen(), "hashes": hashes, "index": index, "cohorts": cohorts}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
