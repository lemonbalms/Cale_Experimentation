"""Check both scale comparisons independently and keep full-chain gates distinct."""

import json
from pathlib import Path

from experiments.cale import bypass_audit as prev
from experiments.cale import causal_normswap as p
from experiments.cale import preflight
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("normswap", "renormswap")


def history():
    seen = prev.history()
    for k in prev.CURRENT:
        r.include(seen, r.experiment(k).rows())
    check(len(seen) == 4800, "previous trials")
    return seen


def reconstruct(v, k):
    if k in prev.p.TESTS:
        return prev.reconstruct(v, k)
    reverse = k.startswith("r")
    tag = "r" if reverse else ""
    name = k.removeprefix("r")
    sign = -1 if reverse else 1
    if k in p.EXTRA:
        x = "via" if reverse else "base"
        delta = [sign * (v[k + s] - v[x]) for s in ("", "_rot1", "_rot2")]
    else:
        scale, which = name.split("_")
        one, two = ("skip", "a_at_s") if scale == "s" else ("s_at_a", "attn")
        if which == "attn":
            one, two = two, one
        delta = [
            sign * (v[tag + one + s] - v[tag + two + s]) for s in ("", "_rot1", "_rot2")
        ]
    return delta[0], delta[1:]


def verify(frame, t, ans, j):
    prev.verify(frame, t, ans, j)
    verified = {}
    for name, swap in (("attn", "a_at_s"), ("skip", "s_at_a")):
        q = {}
        for scale in ("s", "a"):
            key = name if scale == name[0] else swap
            pairs = [k + scale + "_" + name for k in ("", "r")]
            q[scale] = all(frame["both"][k] for k in [key, "r" + key, *pairs])
        q["local"] = q["s"] and q["a"]
        q["shared"] = [
            i
            for i in frame["branches"][name]["undo"]
            if i in frame["moves"][swap]["strict"]
            and i in frame["moves"]["r" + swap]["strict"]
        ]
        q["chain"] = (
            q["local"]
            and frame["branches"][name]["reversible"]
            and prev.balanced(q["shared"])
        )
        q["full"] = q["chain"] and prev.balanced(
            [i for i in q["shared"] if i in frame["moves"]["all"]["strict"]]
        )
        verified[name] = q
    check(verified == t["matched"], "matched claim")
    frame["matched"] = verified


def audit(root):
    check(p.MULTIPLICITY == 112 and len(p.TESTS) == 28, "paired tests")
    data = r.audit(root, CURRENT, p, reconstruct, history())
    for key in CURRENT:
        m = r.experiment(key)
        folder = root / m.NAME
        rec = preflight.read(folder / "report.json")
        rows, z, _ = r.a.report.base.raw(
            folder, m, r.experiment(key + "_report").FROZEN
        )
        check(z["base"] == z["reset"] and z["via"] == z["open"], "restore")
        ans, _, _ = r.a.collect(rows, z, rec)
        for j, t in enumerate(rec["tests"]):
            verify(data["trials"][m.NAME]["frames"][j], t, ans, j)
    for j, q in enumerate(data["replication"]):
        trials = [t["frames"][j] for t in data["trials"].values()]
        q["path"] = {
            k: all(f["transfer"][k] for f in trials) for k in ("passes", "full")
        }
        q["terms"] = {
            k: [
                name
                for name in ("skip", "attn")
                if all(f["branches"][name][k] for f in trials)
            ]
            for k in ("transfer", "reversible", "dominates", "full")
        }
        q["matched"] = {
            k: [
                name
                for name in ("skip", "attn")
                if all(f["matched"][name][k] for f in trials)
            ]
            for k in ("s", "a", "local", "chain", "full")
        }
    return data


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
