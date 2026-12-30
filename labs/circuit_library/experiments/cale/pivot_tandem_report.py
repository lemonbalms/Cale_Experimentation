"""Confirm joint transfer after selecting streams 0 and 2 on separate prompts."""

import json

from experiments.cale import pivot_strand_report as s
from experiments.cale import pivot_tandem as p
from experiments.cale import (
    preflight,
    trio_stats,
)
from experiments.cale.causal_stats import check


def validate(row, i):
    check(set(row) == {"scores", "turns"}, "417 schema")
    s.coverage(row, p)


def pair_effect(first, last, j, cell):
    t = last["5"]["T"][:, j]
    a, b = [last[k]["T"][:, j] for k in ("1", "4")]
    delta = t.astype(int) - a - b
    lower = trio_stats.exact_lower(delta, denom=p.FAMILY * 40)
    blocks = delta.reshape(4, 24).sum(1).tolist()
    gap = s.r.at((first, last), "loss", j)
    singles = [s.sign(t, v, p.FAMILY) for v in (a, b)]
    excess = min(blocks) > 0 and lower > 0
    return {
        "pass": bool(
            cell["verdict"]["5"]["pass"] and excess and all(x["pass"] for x in singles)
        ),
        "singles": singles,
        "blocks": blocks,
        "lower": lower,
        "excess": int(delta.sum()),
        "logit_interaction": float((gap["5"] - gap["1"] - gap["4"]).mean()),
    }


def main(root=p.ROOT):
    jobs, hashes, fold = s.r.base.load(
        root, p, "tandem", 417, "lattice", validate, source_id=406
    )
    for j in range(3):
        name = f"pivot-415/filament-{j}.json"
        other = s.r.base.r.screen.raw.read(root / name, hashes)
        check(
            other["spec"] == p.prev.spec()
            and other["tokens"]
            == preflight.read(root / f"pivot-417/tandem-{j}.json")["tokens"],
            "shared inputs",
        )
        for a, b in zip(jobs[j], other["rows"], strict=True):
            check(
                all(
                    a["scores"][k] == b["scores"][k] for k in p.ARMS if k in p.prev.ARMS
                )
                and a["turns"]["15"] == b["turns"]["15"],
                "matched full exchange",
            )
    out = s.analyze(jobs, p)
    for i in range(0, 24, 2):
        panel = p.PANELS[i // 8]
        verb, word, _ = p.FRAMES[i % 8]
        first, last = [s.collect(jobs, k, p)[1] for k in (i, i + 1)]
        for j, ch in enumerate(panel):
            cell = out["cells"][f"{panel}.{verb}.{word}.{ch}"]
            cell["pair"] = pair_effect(first, last, j, cell)
            out["count"] += 3
    check(out["count"] == 2520 <= p.FAMILY, "417 test count")
    return {**out, "hashes": hashes, "fold": fold}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
