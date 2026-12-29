"""Retain every predeclared question, including failed original answers."""

import json

import numpy as np

from experiments.cale import atlas_data as data
from experiments.cale import atlas_plan as p
from experiments.cale import hinge_report as hinge
from experiments.cale import lab_plan, preflight, spacing_data
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def contrasts(z, y):
    old = {k: strength(v, y[:, 0]) for k, v in z.items()}
    new = {k: strength(v, y[:, 1]) for k, v in z.items()}
    out = {}
    for metric in ("margin", "choice"):
        out["site." + metric + ".source"] = old["l"][metric]
        for step, target, key, controls in (
            ("site", new, "add", ("l", "minus", "rot0", "rot1", "wrong")),
            (
                "block",
                old,
                "u.block",
                ("add", "v.block", "w.block", "u.block0", "u.block1"),
            ),
            ("keep", new, "u.keep", ("l", "v.keep", "w.keep", "u.keep0", "u.keep1")),
        ):
            value = target[key][metric]
            out[step + "." + metric + ".target"] = value
            for alt in controls:
                out[step + "." + metric + ".vs_" + alt] = value - target[alt][metric]
    return out


def compare(a, b, y):
    x = strength(a, y[:, 1])["choice"] > 0
    ref = strength(b, y[:, 1])["choice"] > 0
    n = len(y)
    return {
        "n": n,
        "new": int(x.sum()),
        "reference_new": int(ref.sum()),
        "lost": int((ref & ~x).sum()),
        "gained": int((x & ~ref).sum()),
        "retained": bool(
            5 * min(x.sum(), ref.sum()) >= 4 * n and 10 * (ref.sum() - x.sum()) <= n
        ),
    }


def assess(z, y, logs):
    n = len(y)
    check(
        np.array_equal(z["u.rescue"], z["add"])
        and np.array_equal(z["u.revert"], z["l"]),
        "restoration",
    )
    ratio = np.array([r["wrong_ratio"] for r in logs])
    check(np.isfinite(ratio).all(), "norm")
    diag = hinge.diagnostics(
        [{k: v for k, v in r.items() if k != "wrong_ratio"} for r in logs], False, n=n
    )
    diag["wrong_max_relative_error"] = float(abs(ratio - 1).max())
    stats = spacing_data.tests(contrasts(z, y), size=n // 4)
    good = {
        step: all(v["pass"] for k, v in stats.items() if k.startswith(step + "."))
        for step in ("site", "block", "keep")
    }
    comparison = compare(z["add"], z["paired"], y)
    site = (
        good["site"]
        and diag["edit"]["passed"]
        and not any(diag["prefix23"]["changed_lists"])
        and diag["wrong_max_relative_error"] <= 0.02
    )
    path = (
        site
        and comparison["retained"]
        and diag["outside24"]["changed_lists"][0] == 0
        and all(good[x] and diag[x]["passed"] for x in ("block", "keep"))
    )
    pairs = {}
    for pair in p.PAIRS:
        keep = (y[:, 0] == ord(pair[0]) - 65) & (y[:, 1] == ord(pair[1]) - 65)
        if keep.any():
            check(keep.sum() == 16, "letter balance")
            pairs[pair] = compare(z["add"][keep], z["paired"][keep], y[keep])
            pairs[pair]["wrong_new"] = int(
                (strength(z["wrong"][keep], y[keep, 1])["choice"] > 0).sum()
            )
    return {
        "comparison": comparison,
        "joint": hinge.joint(z | {"lu": z["add"]}, y),
        "counts": hinge.summary(z, y),
        "by_pair": pairs,
        "diagnostics": diag,
        "tests": stats,
        "passed": good,
        "specific": site,
        "path": path,
    }


def study(rows, labels, method):
    indices = [i for i in range(96) if method in p.methods(p.PAIRS[i % 6])]
    check(len(indices) == (96 if method == "direct" else 48), "sample")
    y = labels[indices]

    def array(key):
        return np.array([rows[i]["scores"][key] for i in indices])

    z = {key: array(method + "." + key) for key in p.ARMS}
    z.update({k: array(k) for k in ("l", "paired", "reverse.l", "second.l")})
    for k in ("reverse.", "second."):
        z[k + "add"] = array(k + method)
    report = assess(z, y, [rows[i]["checks"][method] for i in indices])
    if method == "star":
        report["vs_direct"] = compare(z["add"], array("direct.add"), y)
    return report


def main(root):
    gate = data.main(root)
    check(
        gate == preflight.read(p.ROOT / "atlas-native.json") and gate["eligible"],
        "baseline",
    )
    base, _ = data.load(root, "base")
    raw, hashes = data.load(root, "edit")
    groups = {}
    for g in p.COHORTS:
        rows, y = data.group(raw, g)
        for a, b in zip(rows, data.group(base, g)[0], strict=True):
            check(
                a["prefix"] == b["prefix"]
                and all(a["scores"][k] == v for k, v in b["scores"].items()),
                "original replay",
            )
        groups[g] = {m: study(rows, y, m) for m in ("direct", "star")}
    decisions = {}
    for m in ("direct", "star"):
        reports = [v[m] for v in groups.values()]
        decisions[m] = {
            "specific": all(v["specific"] for v in reports),
            "retained": all(v["comparison"]["retained"] for v in reports),
            "path": all(v["path"] for v in reports),
        }
    return {
        "hashes": hashes,
        "frozen": lab_plan.digest(p.inputs()),
        "groups": groups,
        "decisions": decisions,
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
