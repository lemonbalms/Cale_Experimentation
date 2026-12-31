"""Post-hoc, paired reversal counts. Never infer an item path from separate totals."""

import json

import numpy as np

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_partition as partition
from experiments.cale import pivot_strait_report as report
from experiments.cale.causal_stats import check


def reversal(f, site="all", gate=0):
    check(f.shape == (len(p.CORNERS), 96) and np.isfinite(f).all(), "grid")
    a = report.interaction(f, "none", site, gate)
    b = report.interaction(f, site, site, gate)
    return (a < 0) & (b > 0)


def paired(scores):
    flags = {s: reversal(scores[s]) for s in p.STAGES}
    before, after, fixed, final = (flags[s] for s in ("pre", "post", "fixed", "live"))
    path = before & after & final
    gate = reversal(scores["live"], gate=1)
    flags.update(
        gateFlip=gate,
        throughGate=before & after,
        throughFinal=path,
        throughBothGates=path & gate,
        throughBothMLPs=path & fixed,
        fixedOnly=fixed & ~final,
        liveOnly=final & ~fixed,
    )
    for site in p.GROUPS:
        put = reversal(scores["live"], site)
        other = reversal(scores["live"], "no_" + site)
        flags[site] = put
        flags[site + ".path"] = path & put
        flags[site + ".exclusive"] = path & put & ~other
    return {key: int(x.sum()) for key, x in flags.items()}


def run(root=p.ROOT):
    doc = json.loads((root / "pivot-strait.json").read_bytes())
    jobs, meta = report.verify.load(root)
    check(all(doc[k] == v for k, v in meta.items()), "source")
    result = []
    for c in range(3):
        for head in p.HEADS:
            h = str(head)
            counts = []
            for i in range(p.CELLS):
                if p.indices(i)[1] != c:
                    continue
                for z in (0, 1):
                    scores = {}
                    for stage in p.STAGES:
                        parts = [partition.grid(job, i, z, stage, h) for job in jobs]
                        scores[stage] = np.stack(parts, axis=-1).reshape(
                            len(p.CORNERS), 96
                        )
                    item = paired(scores)
                    ref = doc["rows"][2 * i + z]
                    check(
                        (ref["row"], ref["placement"], ref["context"]) == (i, z, c)
                        and all(item[s] == ref[s][h]["flips"]["flip"] for s in p.STAGES)
                        and item["gateFlip"] == ref["live"][h]["flips"]["gateFlip"],
                        "condition marginals",
                    )
                    counts.append(item)
            check(len(counts) == 16, "coverage")
            result.append(dict(context=c, head=h, **report.add_fields(counts)))
    return {"postHoc": True, "hashes": meta["hashes"], "groups": result}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False, separators=(",", ":")))
