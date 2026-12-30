"""Descriptive within-list separation of shared letter shift and answer tracking."""

import hashlib
import json

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_kiwi as p
from experiments.cale import pivot_kiwi_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_pear_balance import split, summary


def response(rows):
    out = {}
    for k in p.BASES:
        a, b, c = (rows(k + "_" + s) for s in ("source", "frozen", "live"))
        out[k + "_frozen"] = b - a
        out[k + "_live"] = c - a
        out[k + "_update"] = c - b
    for a, b in p.CHANGES:
        for t in p.STAGES:
            out[f"{a}_vs_{b}_{t}"] = out[a + "_" + t] - out[b + "_" + t]
    check(set(out) == set(p.TESTS), "effects")
    return out


def describe(jobs, panel, g, cue):
    offset = 8 * p.PANELS.index(panel) + int(cue == "last")
    frames = []
    for i in range(offset, offset + 8, 2):

        def scores(k, i=i):
            v = data.read(jobs, i, "routes", g, "scores", k)
            return v[..., 2:4] - v[..., :2]

        frames.append(response(scores))
    results = {}
    for j, contrast in enumerate(("ca", "db")):
        series = []
        for frame in frames:
            point = {
                k + "." + name: v
                for k, d in frame.items()
                for name, v in split(d[:, :, j]).items()
            }
            series.append(point)
        rates = {k: summary([x[k][:, :, j] for x in frames]) for k in frames[0]}
        check(all(sum(v.values()) == 96 for v in rates.values()), "one list one vote")
        results[contrast] = {
            "intervals": paired.intervals(series, seed=p.SEED),
            "counts": rates,
        }
    return results


def main(root=p.ROOT):
    r = json.loads((root / "pivot-kiwi.json").read_bytes())
    check(r["spec"] == p.spec() and r["count"] == 184320, "paired source")
    jobs = []
    for j in range(3):
        name = f"pivot-509/kiwi-{j}.json"
        buf = (root / name).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == r["hashes"][name], "raw")
        item = json.loads(buf)
        check(item["tokens"] == data.TOKENS[j] and item["job"] == j, "worker order")
        jobs.append(item["rows"])
    out = {}
    for panel in p.PANELS:
        for g in p.CHANNELS:
            for cue in ("first", "last"):
                v = describe(jobs, panel, g, cue)
                for contrast, z in v.items():
                    for k in p.TESTS:
                        a, b = [
                            r["intervals"][f"{panel}.{c}.{cue}.{g}"][
                                k + "." + contrast
                            ][0]
                            for c in panel[:2]
                        ]
                        check(
                            abs(z["intervals"][k + ".common"][0] - (a + b) / 2) < 1e-10
                            and abs(z["intervals"][k + ".tracking"][0] - (b - a) / 2)
                            < 1e-10,
                            "audit means",
                        )
                out[f"{panel}.{cue}.{g}"] = v
    return {"descriptive": True, "profiles": out}


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
