"""Descriptive summaries from equal-size cells. No additional hypothesis tests."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_mace as p
from experiments.cale.causal_stats import check


def counts(matrix):
    a = np.asarray(matrix)
    check(a.shape == (3, 3) and (a >= 0).all(), "transition matrix")
    return {
        "before": int(a[0].sum()),
        "after": int(a[:, 0].sum()),
        "gain_tie": int(a[1, 0]),
        "gain_wrong": int(a[2, 0]),
        "loss_tie": int(a[0, 1]),
        "loss_wrong": int(a[0, 2]),
    }


def summarize(rows):
    def values(k):
        return np.array([r["means"][k] for r in rows])

    gap = {key: values(key)[:, 1] for key in p.PAIRS}
    for key in ("up", "gate", "joint"):
        q = {"up": "101", "gate": "110", "joint": "100"}[key]
        diff = values("live") - values("need_" + key)
        expected = [counts(r["matrix"][q]) for r in rows]
        check(
            all(
                abs(v[3] * 96 - (w["after"] - w["before"])) < 1e-10
                for v, w in zip(diff, expected, strict=True)
            ),
            "restored hits",
        )
    check(
        np.allclose(gap["other"] + gap["need_joint"], gap["live"], rtol=0, atol=1e-12),
        "joint identity",
    )
    return {
        "n": len(rows) * 96,
        "paired_cells": sum(r["paired"] for r in rows),
        "attenuation_cells": sum(r["attenuated"] for r in rows),
        "means": {k: values(k).mean(0).tolist() for k in (*p.PAIRS, *p.SCALARS)},
        "range_gap": {k: [float(v.min()), float(v.max())] for k, v in gap.items()},
        "strict": {
            k: counts(np.sum([r["matrix"][k] for r in rows], 0))
            for k in (*p.VERTICES, "fixed")
        },
        "interactions": {
            k: float(np.mean([r["interaction"][k] for r in rows])) for k in p.VERTICES
        },
        "routes": {
            k: np.sum([r["routes"][k] for r in rows], 0).tolist()
            for k in ("r38", "r39")
        },
        "energy": np.sum([r["energy"] for r in rows], 0).tolist(),
    }


def report(d):
    groups = defaultdict(list)
    for k, pair in d["frames"].items():
        panel, group, word, cue = k.split(".")
        for i, r in pair.items():
            code = p.CODES[p.CONTEXTS.index(group)][int(i)]
            answer = "B" if code[int(cue)] == "B" else "other"
            for tag in (
                "all",
                group,
                code,
                f"{group}.panel{panel}",
                f"{group}.{word}",
                f"{group}.target_{answer}",
            ):
                groups[tag].append(r)
    check(
        len(groups["all"]) == 48 and all(len(groups[c]) == 16 for c in p.CONTEXTS),
        "frame count",
    )
    return {key: summarize(rows) for key, rows in groups.items()}


if __name__ == "__main__":
    print(
        json.dumps(
            report(json.loads((p.ROOT / "pivot-mace.json").read_bytes())),
            allow_nan=False,
        )
    )
