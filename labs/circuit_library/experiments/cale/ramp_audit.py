"""Independent paired-list checks of partial, full and fixed-midpoint interventions."""

import json
from pathlib import Path

import numpy as np

from experiments.cale import arrival_audit as prev
from experiments.cale import causal_ramp as p
from experiments.cale import preflight
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("ramp", "reramp")


def history():
    seen = prev.history()
    for mod in prev.CURRENT:
        r.include(seen, r.experiment(mod).rows())
    check(len(seen) == 4608, "previous list count")
    return seen


def reconstruct(v, k):
    if k == "context":
        x, y = v["last50"], v["cut50"]
        return y - x, [
            v["prefix_rot1"] - x,
            v["prefix_rot2"] - x,
            y - v["unprefix_rot1"],
            y - v["unprefix_rot2"],
        ]

    def pair(key):
        if key in p.BACK:
            return [v["via"] - v[key + tag] for tag in ("", "_rot1", "_rot2")]
        return [v[key + tag] - v["base"] for tag in ("", "_rot1", "_rot2")]

    if "_vs_" in k:
        a, n = k.split("_vs_")
        b = ("last" if a.startswith("last") else "cut") + n
        f = [x - y for x, y in zip(pair(a), pair(b), strict=True)]
    else:
        f = pair(k)
    return f[0], f[1:]


def association(m, h, rec):
    """Independent pairwise covariance form, including within-resample recentering."""
    x = m.reshape(48, 4)
    y = h.reshape(48, 4).astype(float)
    kernel = ((x[:, None] - x[None, :]) * (y[None, :] - y[:, None])).mean(-1) / 2
    panels = [kernel[:24, :24].mean(), kernel[24:, 24:].mean()]
    samples = []
    for w in np.array_split(r.weights(), 20):
        samples.append(((w @ kernel) * w).sum(1) / 48**2)
    values = np.sort(np.concatenate(samples))

    def bound(q):
        idx = (len(values) - 1) * q
        return values[int(idx)] * (1 - idx % 1) + values[int(idx) + 1] * (idx % 1)

    q = 0.025 / 60
    ci = [bound(q), kernel.mean(), bound(1 - q)]
    check(
        np.allclose(ci + panels, rec["ci"] + rec["panels"], rtol=0, atol=1e-10),
        "association intervals",
    )
    check(rec["passes"] == bool(min(*panels, ci[0]) > 0), "association gate")


def verify_rows(folder, m, rep):
    rows, z, _ = r.a.report.base.raw(
        folder, m, r.experiment(m.NAME.split("-")[0] + "_report").FROZEN
    )
    ans, _, _ = r.a.collect(rows, z, rep)
    mat = {}
    for name in m.ARMS:
        mat[name] = np.array(
            [
                ans[j, e, s, name][i]
                for i in range(48)
                for j in (0, 1)
                for e in (0, 1)
                for s in (0, 1)
            ]
        ).reshape(48, 2, 2, 2)
    for k in ("base", "via"):
        v = [sorted(z[k][r["id"]], reverse=True) for r in rows]
        margin = [a[0] - a[1] for a in v]
        check(np.array_equal(margin, np.ravel(rep["margins"][k])), "margin")
    check(z["base"] == z["reset"] and z["via"] == z["open"], "reset flags")
    for j, t in enumerate(rep["tests"]):
        for k, entry in t["transitions"].items():
            source = "via" if k.startswith("cut") or k == "via" else "base"
            value = k
            if k.startswith("prefix"):
                source = "last50"
                if k == "prefix":
                    value = "cut50"
            if k.startswith("unprefix"):
                source = "cut50"
                if k == "unprefix":
                    value = "last50"
            x, y = mat[source][:, j], mat[value][:, j]
            table = np.bincount((5 * x + y).ravel(), minlength=25).reshape(5, 5)
            check(
                table.tolist() == entry["counts"]
                and table[:, 3].sum() == entry["right"]
                and table[:, 4].sum() == entry["ties"]
                and table[:, 1:3].sum() == entry["middle"]
                and table.sum() - np.trace(table) == entry["changed"],
                "transition table",
            )
            if k in t["association"]:
                association(
                    np.array(rep["margins"][source])[:, j], x != y, t["association"][k]
                )
        check(
            len(t["transitions"]) == 26 and len(t["association"]) == 4,
            "all control arms",
        )
    return mat


def adjudicate(frame, t, mat, j):
    both = frame["both"]
    strict = frame["strict"]
    eligible = strict["all"] and strict["via"]
    moves = frame["moves"]
    results = {}
    for key in ("25", "50", "100"):
        needed = ["via", "last" + key, "cut" + key]
        shared = [i for i in range(48) if all(i in moves[k]["strict"] for k in needed)]
        whole = [i for i in shared if i in moves["all"]["strict"]]

        def passes(ids):
            return bool(ids) and ids[0] < 24 <= ids[-1]

        ok = eligible and all(strict[k] for k in needed) and passes(shared)
        results[key] = {
            "shared": shared,
            "whole": whole,
            "passes": ok,
            "full": ok and passes(whole),
        }
    check(t["routes"] == results, "route")
    good = []
    for i in moves["via"]["strict"]:
        valid = True
        for k, expected in (
            ("last50", [0, 3]),
            ("cut50", [3, 0]),
            ("prefix_rot1", [0, 3]),
            ("prefix_rot2", [0, 3]),
            ("unprefix_rot1", [3, 0]),
            ("unprefix_rot2", [3, 0]),
        ):
            valid &= mat[k][i, j].tolist() == [expected, expected]
        if valid:
            good.append(i)
    context = {
        "witnesses": good,
        "passes": eligible and both["context"] and passes(good),
    }
    sensitive = [
        k
        for k in ("last", "cut")
        if all(t["association"][k + "100_" + suffix]["passes"] for suffix in p.ROT)
    ]
    monotone = eligible and all(v for k, v in both.items() if "_vs_" in k)
    check(
        context == t["context"]
        and monotone == t["monotone"]
        and sensitive == t["sensitive"],
        "fixed hypotheses",
    )
    frame.update(
        routes=results, context=context, monotone=monotone, sensitive=sensitive
    )


def audit(root):
    check(p.MULTIPLICITY == 60, "family size")
    a = r.audit(root, CURRENT, p, reconstruct, history())
    for key in CURRENT:
        m = r.experiment(key)
        folder = root / m.NAME
        rec = preflight.read(folder / "report.json")
        mat = verify_rows(folder, m, rec)
        for j, t in enumerate(rec["tests"]):
            adjudicate(a["trials"][m.NAME]["frames"][j], t, mat, j)
    for j, s in enumerate(a["replication"]):
        frames = [t["frames"][j] for t in a["trials"].values()]
        for k in ("passes", "full"):
            s[k] = [
                n for n in ("25", "50", "100") if all(f["routes"][n][k] for f in frames)
            ]
        s["context"] = all(f["context"]["passes"] for f in frames)
        s["monotone"] = all(f["monotone"] for f in frames)
        s["sensitive"] = [
            k for k in ("last", "cut") if all(k in f["sensitive"] for f in frames)
        ]
    return a


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
