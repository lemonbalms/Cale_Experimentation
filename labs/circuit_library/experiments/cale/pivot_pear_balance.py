"""Descriptive within-list separation of shared letter shift and answer tracking."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_pear as p
from experiments.cale import pivot_pear_data as data
from experiments.cale.causal_stats import check


def split(response):
    check(response.shape == (96, 2), "oriented pair")
    low, high = response.T
    return {"common": (low + high) / 2, "tracking": (high - low) / 2}


def summary(items):
    check(len(items) == 4, "matched phrasings")
    raw = np.stack(items)
    x, y = raw.mean(0).T
    shared = split(raw.mean(0))
    check(
        np.allclose(shared["common"] + shared["tracking"], y)
        and np.allclose(shared["common"] - shared["tracking"], x),
        "split undo",
    )
    return {
        "both_positive": int(((x > 0) & (y > 0)).sum()),
        "both_negative": int(((x < 0) & (y < 0)).sum()),
        "both_correct": int(((x < 0) & (y > 0)).sum()),
        "both_wrong": int(((x > 0) & (y < 0)).sum()),
        "ties": int(((x == 0) | (y == 0)).sum()),
    }


def response(rows):
    # Keep the same vocabulary contrast at both endings.
    raw = {k: rows(k) for k in sorted(data.NAMES)}
    out = {}
    for k in (*p.MOVES, "edit_restore_live", "edit_sw_drop_live", "edit_nt_drop_live"):
        edit = k.startswith("edit_")
        name = k[5:-5] if edit else k
        start = p.arm("edit" if edit else "original", p.start(name), "live")
        out[k] = raw[k] - raw[start]
    for k in p.FOCUS:
        out["loss_" + k] = out[k] - out[f"edit_{k}_live"]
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
    r = json.loads((root / "pivot-pear.json").read_bytes())
    check(r["spec"] == p.spec() and r["count"] == 226560, "paired source")
    jobs = []
    for j in range(3):
        name = f"pivot-505/pear-{j}.json"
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
                    for k in p.MOVES:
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
