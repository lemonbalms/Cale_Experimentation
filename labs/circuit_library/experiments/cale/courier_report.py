"""Score every early input and its later route, holding original and fixed layouts apart."""

import json
import sys

import numpy as np

from experiments.cale import contrast_space as space
from experiments.cale import courier_data as data
from experiments.cale import courier_plan as p
from experiments.cale import legend_read as read
from experiments.cale import lookup_report as r
from experiments.cale.causal_stats import check

METRICS = ("score", "choice")
ROUTES = {
    "source": ("send", "complement"),
    "through12": ("erase", "tail", "prefix", "remove"),
    "last": ("last",),
    "six": ("six",),
    "combined": ("joint",),
}
WIN = r.b.common.winner


def paired(x, bit):
    return np.take(x, np.arange(16) ^ bit, axis=2)


def stats(x):
    t = r.bound(x)
    return {k: v for k, v in t.items() if k != "failed"}


def contrast(f, src, metric, name, layout):
    """Orient to the recipient's letter, including in the reverse paired experiment."""
    d = src.split(".")[1]
    bit = p.MASKS[d]
    reverse = name == "complement"
    start, end, orientation = p.CONTRASTS["send" if reverse else name]

    def read_arm(label):
        if label == "native":
            key = label
        else:
            key = (
                src
                + "."
                + ("fixed" if label == "direct" and layout == "fixed" else label)
            )
        x = f[key][metric]
        if not reverse:
            return x
        # The two possible letter identities reverse only for label, not for slot.
        return paired(x, bit) * (-1 if d == "label" else 1)

    anchor = read_arm(start)
    move = read_arm(end)
    raw = (anchor - move) * orientation * (-1 if reverse else 1)
    return raw, [np.abs(anchor - read_arm(end + ext)) for ext in (".n0", ".n1")]


def pass_route(terms):
    ok = {k: all(x["pass"] for x in vals.values()) for k, vals in terms.items()}
    local = {k: all(ok[v] for v in deps) for k, deps in ROUTES.items()}
    passed = {k: gate and local["source"] for k, gate in local.items()}
    passed["combined"] &= passed["through12"] and passed["six"]
    return passed


def contrasts(f, layer, metric):
    all_parts = {}
    for part in p.PARTS:
        terms = {}
        fixed = {}
        for name in (*p.CONTRASTS, "complement"):
            for layout in (
                ("live", "fixed")
                if name in ("send", "erase", "complement")
                else ("live",)
            ):
                raw, ctrl = contrast(f, f"{layer}.label.{part}", metric, name, layout)
                slot, _ = contrast(f, f"{layer}.slot.{part}", metric, name, layout)
                tests = {"raw": stats(raw), "slot": stats(raw - slot)}
                for i, delta in enumerate(ctrl):
                    tests[f"norm{i}"] = stats(raw - delta)
                if part != "other":
                    other, _ = contrast(f, f"{layer}.label.other", metric, name, layout)
                    tests["other"] = stats(raw - other)
                (terms if layout == "live" else fixed)[name] = tests
        passes = pass_route(terms)
        same_background = pass_route(terms | fixed)
        robust = {k: passed and same_background[k] for k, passed in passes.items()}
        all_parts[part] = {
            "live": terms,
            "fixed": fixed,
            "passes": passes,
            "fixed_passes": same_background,
            "robust": robust,
        }
    pref = {}
    for primary in ("digits", "tag"):
        pairs = {}
        for layout in ("live", "fixed"):
            main, _ = contrast(f, f"{layer}.label.{primary}", metric, "send", layout)
            for other in p.PARTS:
                if other == primary:
                    continue
                rival, _ = contrast(f, f"{layer}.label.{other}", metric, "send", layout)
                pairs[layout + "." + other] = stats(main - rival)
        pref[primary] = {
            "tests": pairs,
            "pass": all(t["pass"] for t in pairs.values())
            and all_parts[primary]["robust"]["source"],
        }
    return {"parts": all_parts, "preference": pref}


def layout_gap(v, fixed):
    a, b = WIN(v), WIN(fixed)
    diff = np.abs(v - fixed)
    return {
        "unequal": int((diff.max(-1) > 0).sum()),
        "changed": int((a != b).sum()),
        "unique": int(((a != b) & (a != 4) & (b != 4)).sum()),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
    }


def geometry(coords, y, centers):
    a = read.cosine(coords[:, :3], centers["r"])
    b = read.cosine(coords[:, 3:], centers["v"])
    expected = np.column_stack([y[0].ravel(), y[1].ravel()])
    item = {}
    for k, cos in (("r", a), ("v", b), ("both", a + b)):
        found = read.decode(cos)
        hits = (found == expected).all(axis=1)
        item[k] = {
            "matches": int(hits.sum()),
            "min": int(hits.reshape(r.DIMS).sum(0).min()),
            "undetermined": int((found[:, 0] < 0).sum()),
        }
    return item


def outcomes(scores, y, pred, src):
    base = WIN(scores["native"])
    out = {}
    for arm in (*p.ENDPOINTS, "fixed", "complement"):
        name = src + "." + arm
        full = src + ".direct"
        v = (
            paired(scores[full], p.MASKS[src.split(".")[1]])
            if arm == "complement"
            else scores[name]
        )
        # The direct live/fixed comparison and all forecast counts are vs original.
        target = pred["forecasts"]["digits"].get(name, "target")
        obs = r.counts(v, base, y, scores["native"], y[int(target == "rival")])
        for k in ("predicted", "correctness_predicted", "transition_predicted"):
            del obs[k]
        if arm not in ("fixed", "complement"):
            for model, table in pred["forecasts"].items():
                guess = y[int(table[name] == "rival")]
                got = r.counts(v, base, y, scores["native"], guess)
                obs[model] = {
                    k: got[k]
                    for k in (
                        "predicted",
                        "correctness_predicted",
                        "transition_predicted",
                    )
                }
        out[arm] = obs
    return out


def same_cases(x, y, src):
    """Paired descriptive tests only; all decision bounds use every row."""
    original = WIN(x["native"])
    tracked = y[0] == original
    u = {k: WIN(x[src + "." + k]) for k in (*p.ENDPOINTS, "fixed")}
    take = tracked & (u["direct"] == y[1])
    reset = take & (u["cut"] == y[0])
    on_native = u["tail"] == y[1]
    applied = (u["prefix"] == y[1]) & (u["rest"] == y[0])
    six = u["six"] == y[1]
    stable = take & (u["fixed"] == y[1])
    both = tracked & (u["joint"] == y[1]) & (u["six"] == y[0]) & (u["tail"] == y[0])
    return {
        k: int(v.sum())
        for k, v in {
            "send": take,
            "live_and_fixed": stable,
            "reversed_by_cut": reset,
            "tail_alone": take & on_native,
            "both_tail_checks": reset & on_native,
            "all_tail_checks": reset & on_native & applied,
            "changed_six": take & six,
            "combined_only": both,
            "last_sufficient": take & (u["last"] == y[1]),
        }.items()
    }


def one(pair):
    rows, x, y, coords, refs = data.gather(pair)
    pred = p.forecasts(rows)
    check(
        np.array_equal(y[0].ravel(), pred["target"])
        and np.array_equal(y[1].ravel(), pred["rival"]),
        "predictions",
    )
    features = {k: r.b.features(v, y) for k, v in x.items()}
    screen = r.native(features["native"])
    home = p.ROOT / "contrast-183"
    check(space.sha(home / "basis.npz") == p.RULES["basis"], "basis")
    a = space.load_basis(home)
    centers = {k: a[k + "_centers"] @ a[k].T for k in ("r", "v")}
    obs = {}
    for src in p.SOURCES:
        obs[src] = {
            "counts": outcomes(x, y, pred, src),
            "layout": layout_gap(x[src + ".direct"], x[src + ".fixed"]),
            "paired": same_cases(x, y, src),
        }
        if ".label." in src:
            obs[src]["geometry"] = geometry(coords[src], y, centers)
    by_layer = {
        str(layer): {k: contrasts(features, layer, k) for k in METRICS}
        for layer in p.LAYERS
    }
    return {"native": screen, "sources": obs, "tests": by_layer, "refs": refs}


def combine(records):
    eligible = all(x["native"]["pass"] for x in records.values())
    joint = {}
    for i in p.LAYERS:
        for part in p.PARTS:
            key = f"{i}.{part}"
            group = {}
            for metric in METRICS:
                entries = [x["tests"][str(i)][metric] for x in records.values()]
                group[metric] = {
                    k: eligible and all(t["parts"][part]["robust"][k] for t in entries)
                    for k in ROUTES
                }
                if part in ("tag", "digits"):
                    group[metric]["preference"] = eligible and all(
                        t["preference"][part]["pass"] for t in entries
                    )
            group["both"] = {
                k: group["score"][k] and group["choice"][k] for k in group["score"]
            }
            slot = [
                x["sources"][f"{i}.slot.{part}"]["counts"] for x in records.values()
            ]
            group["min_keep"] = min(v["min_keep"] for s in slot for v in s.values())
            group["retention"] = group["min_keep"] >= 0.9
            joint[key] = group
    return {
        "distinct": p.history(),
        "all_native": eligible,
        "joint": joint,
        "cohorts": records,
    }


if __name__ == "__main__":
    studies = {}
    for study, pair in p.COHORTS.items():
        print("analyze", study, file=sys.stderr, flush=True)
        studies[study] = one(pair)
    print(json.dumps(combine(studies), ensure_ascii=False, allow_nan=False, indent=2))
