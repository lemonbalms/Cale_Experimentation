"""Compare native losses and switched recoveries without pooling either origin."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_beech_effects as paired
from experiments.cale import pivot_lime as p
from experiments.cale import pivot_lime_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_elm_report import tally
from experiments.cale.pivot_palm_report import summarize
from experiments.cale.pivot_plum_report import counts, replicated


def measure(get, ctx):
    scores = {k: get("scores", k) for k in data.NAMES}
    effects, rotated, valid, behavior = {}, {}, {}, {}
    for k in p.EDGES:
        back = k.startswith("native_")
        src = scores["host" if back else "switch"]
        dst = scores["host" if k == "restore" else k]
        sign = -1 if back else 1
        effects[k] = sign * (dst - src)
        rotated[k] = {s: sign * (get("controls", k, s) - src) for s in p.NULLS}
        valid[k] = ctx["baseline"]["eligible"] and ctx["controls"][k]["matched"]
        behavior[k] = counts(dst, src) if back else counts(src, dst)
    for origin in p.ORIGINS:
        a, b, k = [origin + "_" + t for t in ("curve", "cross", "contrast")]
        effects[k] = effects[a] - effects[b]
        rotated[k] = {s: rotated[a][s] - rotated[b][s] for s in p.NULLS}
        valid[k] = valid[a] and valid[b]
    comparisons = {
        k: {
            m: paired.contrasts(
                effects[k][:, j],
                {s: y[:, j] for s, y in rotated[k].items()},
                valid[k],
                p.FAMILY,
            )
            for j, m in enumerate(p.METRICS)
        }
        for k in p.TESTS
    }
    series = {
        k + "." + m: v[:, j]
        for k, v in {
            "host": scores["host"],
            "switch": scores["switch"],
            **effects,
        }.items()
        for j, m in enumerate(p.METRICS)
    }
    return {"comparisons": comparisons, "behavior": behavior}, series


def process(jobs, i, group):
    truth, ctx = data.context(jobs, i, group)
    panel = p.PANELS[i // 8]

    def get(*path):
        return data.read(jobs, i, "routes", group, *path)

    values = {("scores", k): get("scores", k) for k in data.NAMES}
    for k in p.EDGES:
        for s in p.NULLS:
            values["controls", k, s] = get("controls", k, s)
    rows = []
    for side, letter in enumerate(panel[:2]):
        metrics = {
            k: data.prior.metrics(raw[:, side], truth[:, side], letter)
            for k, raw in values.items()
        }
        rows.append(measure(lambda *path, vals=metrics: vals[path], ctx))
    return rows, ctx


def profile(grids, side, group):
    grid = np.stack(grids)[:, :, side][:, :, :, p.members(group)]
    pieces = data.terms(grid)

    def rms(v):
        return float(np.sqrt(np.square(v).sum(-1).mean()))

    triple = pieces["native"]["total"] - pieces["switch"]["total"]
    out = {"triple": rms(triple), "pair_sum": rms(pieces["switch"]["total"] - triple)}
    for origin, terms in pieces.items():
        endpoint = grid[:, :, 0 if origin == "native" else -1, :, 2]
        out[origin] = {}
        for t, v in terms.items():
            realized = endpoint - data.bf16(endpoint - v)
            out[origin][t] = {
                "rms": rms(v),
                "miss": rms(v - realized),
                "changed": int(np.any(realized != 0, axis=-1).sum()),
            }
    return out


def robust(reps):
    shared = {}
    for name, r in reps.items():
        accepted = {}
        for s in paired.DIRECTIONS:
            keys = [
                k for k in p.TESTS if all(k in r[m][s] for m in ("fixed", "margin"))
            ]
            both = [
                t
                for t in (*p.TERMS, "contrast")
                if all(o + "_" + t in keys for o in p.ORIGINS)
            ]
            accepted[s] = {"effects": keys, "both": both}
        shared[name] = accepted
    return shared


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    frames, checks, geometry = {}, {}, {}
    points, groups = defaultdict(list), defaultdict(list)
    for i in range(32):
        panel = p.PANELS[i // 8]
        cue = p.FRAMES[i % 8][-1]
        if i % 8 in (0, 1):
            grids = [data.read(jobs, j, "vertices") for j in range(i, i + 8, 2)]
            for side, c in enumerate(panel[:2]):
                for group in p.GROUPS:
                    geometry[f"{panel}.{c}.{cue}.{group}"] = profile(grids, side, group)
        for group in p.GROUPS:
            key = ".".join((panel, *p.FRAMES[i % 8], group))
            rows, checks[key] = process(jobs, i, group)
            for letter, (rec, series) in zip(panel[:2], rows, strict=True):
                frames[key + "." + letter] = rec
                tag = f"{panel}.{letter}.{cue}.{group}"
                groups[tag].append(rec)
                points[tag].append(series)
    count = tally(frames)
    check(len(frames) == 576 and count == 152064 <= p.FAMILY, "family")
    passed = {
        k: paired.combine([r["comparisons"] for r in v]) for k, v in groups.items()
    }
    repeated = {}
    for k in passed:
        panel, tag = k.split(".", 1)
        if panel.endswith("1"):
            repeated[tag] = replicated(
                [passed[panel[:2] + n + "." + tag] for n in "12"]
            )
    return {
        **meta,
        "count": count,
        "checks": checks,
        "frames": frames,
        "passed": passed,
        "repeated": repeated,
        "robust": robust(repeated),
        "profile": geometry,
        "intervals": {k: paired.intervals(v, seed=p.SEED) for k, v in points.items()},
        "behavior": {k: summarize(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
