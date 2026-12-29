"""Render all eight gate outcomes for both phrasings of each new list offline."""

import hashlib
import json

from experiments.cale import pivot_figure as view
from experiments.cale import pivot_timing as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    ref = p.preflight.read(root / "pivot-timing.json")
    check(ref["plan"] == p.lab_plan.digest(p.PLAN), "edition")
    hashes = {}
    raw = [None] * 384
    for j in range(3):
        shard = view.preflight.read(root / "pivot-271" / f"timing-{j}.json")
        key = f"pivot-271/timing-{j}.json"
        hashes[key] = hashlib.sha256((root / key).read_bytes()).hexdigest()
        check(all(shard[k] == v for k, v in p.metadata(j).items()), "item order")
        raw[j::3] = shard["scores"]
    check(hashes == ref["hashes"], "changed scores")
    data = {}
    for i, g in enumerate(p.GROUPS):
        meta = ref["cohorts"][g]
        rows = {}
        for j, key in enumerate(p.PROMPTS):
            block = raw[i * 192 + j * 96 : i * 192 + j * 96 + 96]
            rows[key] = []
            for t in (0, 1):
                items = []
                for k, (w, r) in enumerate(zip(meta["words"], block, strict=True)):
                    v = [
                        view.decision(r, w, t, 2 * p.I["send." + b] + t) for b in p.BITS
                    ]
                    bits = "".join(str(int(gap > 0)) for _, gap in v)
                    check(
                        bits == meta["profiles"][key][t]["rows"][k], "display verdict"
                    )
                    items.append([view.decision(r, w, t, t)[0], v])
                rows[key].append(items)
        data[g] = {"words": meta["words"], "rows": rows}
    obj = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    check("<" not in obj, "unsafe value")
    return (p.ROOT / "pivot-timing.html.in").read_text().replace("@@DATA@@", obj)


if __name__ == "__main__":
    print(build(), end="")
