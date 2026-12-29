"""Replay both layer 34 studies. Separate carrier tests, orientation and native necessity."""

import json
import re
import sys

import numpy as np

from experiments.cale import pivot_alignment, trio_stats
from experiments.cale import pivot_axis_report as base
from experiments.cale import pivot_conduit as p
from experiments.cale import pivot_locus_report as prior
from experiments.cale.causal_stats import check


def selection(fit):
    check(
        [i for i, t in enumerate(fit) if "selection" in t] == [2],
        "wrong selection layer",
    )
    audit = fit[2]["selection"]
    ids = p.selected(audit["energies"])
    check(ids == audit["heads"], "changed head selection")
    w = audit["columns"]
    check(
        set(w) == {"source", *p.MODES}
        and all(re.fullmatch(r"[0-9a-f]{64}", v) for v in w.values())
        and w["back"] == w["source"]
        and len(set(w.values())) == 5,
        "matrix audit",
    )
    return ids


def read(root, key):
    s = pivot_alignment.Study() if key == "aligned" else p.Study(key)
    rows, hashes, weights, fit, training = base.read(root, study=s, key=key, width=2)
    a = p.preflight.read(root / "pivot-reread.json")
    for v, t in zip(fit, a["fit"], strict=True):
        check(
            np.array_equal(v["means"][:2], t["means"][:2]), "old calibration mismatch"
        )
    selection(fit)
    for item in rows:
        if key == "aligned":
            check(
                item["discarded"]
                == [[record[1][1]] * 2 for record in item["reads"][:2]]
                and all(
                    record[1][13:15] == [record[1][0]] * 2
                    for record in item["reads"][:2]
                ),
                "reassigned history",
            )
        for left, right in p.REPLAY[s.key]:
            for v in item["scores"].values():
                i, j = 4 * s.I[left], 4 * s.I[right]
                check(v[i : i + 4] == v[j : j + 4], "replay failed")
    return s, rows, hashes, weights, fit, training


def ratio(arr, expect):
    return np.linalg.norm(arr, axis=1) / np.linalg.norm(expect, axis=1)[:, None, None]


def geometry(s, rows, fit):
    I = s.I
    m = np.array([[t[1] for t in row["reads"]] for row in rows])
    check(m.shape == (96, 6, 16, 2, 2, 3) and np.isfinite(m).all(), "movement layout")
    n, b, h = np.moveaxis(m, -1, 0)
    check(
        (b > 0).all() and (n >= 0).all() and (abs(h) <= n + 1e-5).all(),
        "movement geometry",
    )
    native = [
        i for k, i in I.items() if k in ("clean", "undo") or k.startswith("native.")
    ]
    check(not n[:, :, native].any() and not n[:, 2, 1].any(), "unedited path")
    means = np.array([v["means"] for v in fit])
    span = (means[..., 0] - means[..., 1]).T.repeat(24, axis=0)
    full = ratio(h[:, :, 2], span)
    other = [0, 1, 3, 4, 5]
    active = [i for i in range(16) if i not in native]
    bad = (abs(full - 1) > 0.02) | (h[:, 2, 2] <= 0)
    for j in active:
        dr = ratio(h[:, other, j], span[:, other])
        bad |= (abs(dr - 1) > 0.02) | (
            (
                (n[:, other, j] >= 0.02 * b[:, other, j])
                & (h[:, other, j] < 0.8 * n[:, other, j])
            ).any(axis=1)
        )
    bad |= (n[:, 2, 2] >= 0.02 * b[:, 2, 2]) & (h[:, 2, 2] < 0.8 * n[:, 2, 2])
    damage = np.array([row["damage"] for row in rows])
    check(np.isfinite(damage).all() and (damage >= 0).all(), "damage")
    controls = {}
    if s.key == "conduit":
        for k in p.SITES:
            keep, drop = [I[k + "." + u] for u in ("keep", "drop")]
            check(
                np.allclose(
                    n[:, 2, keep] ** 2 + n[:, 2, drop] ** 2, n[:, 2, 2] ** 2, rtol=1e-5
                ),
                "head partition",
            )
        check(damage.shape == (96, 2, 2), "activation restore")
        edits = np.array([t["controls"] for t in rows])
        check(edits.shape == (96, 2, 2, 2, 2, 5), "turn design")
        before, after = edits[:, 0], edits[:, 1]
        first, valid = prior.control(before), prior.control(after)
        check(
            np.array_equal(before[..., [0, 3]], after[..., [0, 3]])
            and np.array_equal(before[first], after[first])
            and np.array_equal(before[~valid], after[~valid])
            and np.array_equal(after[:, 0, :, :, 0], after[:, 1, :, :, 0]),
            "control rematch",
        )
        controls = {
            "first_bad": (~first).sum((0, 1, 2)).tolist(),
            "final_bad": (~valid).sum((0, 1, 2)).tolist(),
            "min_direction": after[..., 4].min((0, 1, 2)).tolist(),
            "empty": (after[..., 0] == 0).sum((0, 1, 2)).tolist(),
        }
        missing = (damage <= 0).sum((0, 1)).tolist()
    else:
        check(
            damage.shape == (96, 16, 2, 2)
            and not damage[:, [0, 1, 2, 11, 12, 15]].any(),
            "weight restoration",
        )
        ix = [*range(3, 11), 13, 14]
        missing = (damage[:, ix] <= 0).sum((0, 1, 2)).tolist()
        controls["mean_damage"] = {
            s.ARMS[i]: damage[:, i].mean((0, 1)).tolist() for i in ix
        }
    return {
        "min": full.min((0, 1)).tolist(),
        "max": full.max((0, 1)).tolist(),
        "bad": bad.sum((0, 1)).tolist(),
        "missing": missing,
        "controls": controls,
    }


def mechanism(s, rows, fit):
    ids = selection(fit)
    data = np.array([t["formula"] for t in rows])
    paths = np.array([t["path"] for t in rows])
    check(
        paths.shape == (96, 3, 2, 2, 32)
        and np.isfinite(paths).all()
        and (paths >= 0).all()
        and (paths.sum(-1) > 0).all(),
        "head energies",
    )
    check(
        data.shape == (96, 2, 2, 6)
        and np.isfinite(data).all()
        and (data[..., :5] >= 0).all()
        and np.allclose(paths[:, 1].sum(-1), data[..., 0], rtol=2e-5, atol=1e-16)
        and np.allclose(
            data[..., 0] + data[..., 1] - 2 * data[..., 5],
            data[..., 2],
            rtol=2e-5,
            atol=1e-6 * data[..., 0],
        ),
        "formula consistency",
    )
    raw = np.array([t["reads"][2][1] for t in rows])
    check(
        np.allclose(paths[:, 0].sum(-1), raw[:, 2, :, :, 0] ** 2, rtol=2e-5),
        "V energy mismatch",
    )
    share = paths / paths.sum(-1, keepdims=True)
    x = []
    for cue in [0, 1]:
        d = data[:, :, cue].sum(axis=(0, 1))
        vals = (d[2:5] / d[0]) ** 0.5
        check(d[0] > 0 and d[1] > 0 and np.isfinite(vals).all(), "empty formula")
        per = share[:, :, :, cue].mean((0, 2))
        x.append(
            {
                "fit": float(vals[0]),
                "no_overwrite": float(vals[1]),
                "direct": float(vals[2]),
                "cos": float(d[5] / np.sqrt(d[0] * d[1])),
                "predictive": bool(vals[0] < min(0.1, vals[1], vals[2])),
                "shares": {k: per[:, ix].sum(-1).tolist() for k, ix in ids.items()},
                "by_head": per.tolist(),
            }
        )
    return x


def outcome(pairs, rows):
    records = [t["scores"] for t in rows]
    x = base.decode(pairs, records)
    letters = np.array([r["letters"] for r in records]).reshape(96, 17, 2, 2, 26)
    ref = np.array([[ord(z[-1]) - 65 for z in pair] for pair in pairs])

    def at(idx):
        return np.take_along_axis(letters, idx[:, None, :, None, None], axis=-1)[..., 0]

    x["pair"] = at(ref[:, ::-1]) - at(ref)
    return x


def terms(s, x):
    tests = {}
    arms = (*s.ARMS, "natural")
    for role in range(2):
        for key, metric in (("pair", "margin"), ("donor", "wins")):
            z = {name: x[key][:, j, role] for j, name in enumerate(arms)}

            def add(k, value, role=role, metric=metric):
                tests[f"{k}.{role}.{metric}"] = (value, 0)

            full = z["open"] - z["rest"]
            add("full", full[:, 1])
            if s.key == "conduit":
                alt = np.maximum(z["turn"], z["reverse"]) - z["rest"]
                for op in ("keep", "drop"):

                    def contrast(site, op=op, z=z):
                        return (
                            z[site + ".keep"] - z["rest"]
                            if op == "keep"
                            else z["open"] - z[site + ".drop"]
                        )

                    main = contrast("out")
                    for site in p.SITES:
                        delta = contrast(site)
                        add(f"{site}.{op}", delta[:, 1])
                        add(f"{site}.half.{op}", (2 * delta - full)[:, 1])
                        if site != "out":
                            add(f"over.{site}.{op}", (main - delta)[:, 1])
                    add("out.control." + op, (main - alt)[:, 1])
                    add("cue." + op, main[:, 1] - main[:, 0])
            else:
                for k in p.MODES[:-1]:
                    adjusted = z[k + ".open"] - z[k + ".rest"]
                    add("loss." + k, (full - adjusted)[:, 1])
                    if k == "off":
                        add("loss.half", (full - 2 * adjusted)[:, 1])
                own = x["own_gap" if metric == "margin" else "own"][:, :, role]
                for cue in (0, 1):
                    for ref in ("clean", "natural", "native.other"):
                        add(
                            f"native{cue}." + ref,
                            own[:, arms.index(ref), cue]
                            - own[:, s.I["native.off"], cue],
                        )
    check(
        len(tests) == (84 if s.key == "conduit" else 48) and 2 * (84 + 48) <= p.FAMILY,
        "test budget",
    )
    return tests


def verdict(s, gate, geom, mech, tests):
    native = all(z["pass"] for group in gate.values() for z in group)

    def ready(cue):
        info = geom["controls"]
        return native and not (
            geom["bad"][cue]
            or geom["missing"][cue]
            or (s.key == "conduit" and (info["final_bad"][cue] or info["empty"][cue]))
        )

    out = {
        "native": native,
        "valid": ready(1),
        "equation": native and mech[1]["predictive"],
    }
    for metric in ("margin", "wins"):

        def passed(prefix, metric=metric):
            hits = [
                v["pass"]
                for k, v in tests.items()
                if k.startswith(prefix) and k.endswith("." + metric)
            ]
            check(hits, "missing hypothesis")
            return all(hits)

        ok = ready(1) and passed("full.")
        out["full." + metric] = ok
        if s.key == "conduit":
            for site in p.SITES:
                out[site + ".positive." + metric] = ok and passed(
                    (site + ".keep.", site + ".drop.")
                )
                out[site + ".majority." + metric] = out[
                    site + ".positive." + metric
                ] and passed(site + ".half.")
            out["out.matched." + metric] = out["out.positive." + metric] and passed(
                "out.control."
            )
            out["concentrated." + metric] = (
                out["out.majority." + metric] and out["out.matched." + metric]
            )
            out["superior." + metric] = ok and passed("over.")
            out["cue." + metric] = (
                ready(0) and out["out.matched." + metric] and passed("cue.")
            )
        else:
            out["oriented." + metric] = ok and passed("loss.")
            for cue in (0, 1):
                out[f"native{cue}." + metric] = ready(cue) and passed(f"native{cue}.")
    return out


def analyze(s, pairs, rows, fit):
    x = outcome(pairs, rows)
    arms = (*s.ARMS, "natural")
    gate = base.native_gates(x, arms)
    geom = geometry(s, rows, fit)
    mech = mechanism(s, rows, fit)
    scores = base.summarized({k: v for k, v in x.items() if k != "pair"}, arms)
    per = {}
    for i, k in enumerate(arms):
        per[k] = {
            "margin": x["pair"][:, i].reshape(4, 24, 2, 2).mean(1).tolist(),
            "wins": x["donor"][:, i].reshape(4, 24, 2, 2).sum(1).tolist(),
            "ties": int(
                sum(
                    1
                    for r in rows
                    for a, b in r["scores"]["values"][4 * i : 4 * i + 4]
                    if a == b
                )
            ),
        }
    return x, {
        "gate": gate,
        "geometry": geom,
        "mechanism": mech,
        "scores": scores,
        "letter": per,
    }


def grade(s, pairs, rows, fit):
    x, report = analyze(s, pairs, rows, fit)
    tests = trio_stats.evaluate(terms(s, x), family=p.FAMILY)
    decision = verdict(
        s, report["gate"], report["geometry"], report["mechanism"], tests
    )
    return report | {"tests": tests, "verdict": decision}


def pairing(rows, earlier):
    drift = {}
    for name in ("clean", "rest", "open", "natural"):
        j = 4 * (*p.ARMS["columns"], "natural").index(name)
        i = 4 * (*p.ARMS["conduit"], "natural").index(name)
        drift[name] = [
            k
            for k, (a, b) in enumerate(zip(rows, earlier, strict=True))
            if any(
                a["scores"][v][j : j + 4] != b["scores"][v][i : i + 4]
                for v in base.KEYS
            )
        ]
    for field in ("formula", "path"):
        drift[field] = [
            k
            for k, (a, b) in enumerate(zip(rows, earlier, strict=True))
            if a[field] != b[field]
        ]
    drift["upstream"] = [
        k
        for k, (a, b) in enumerate(zip(rows, earlier, strict=True))
        if any(a["reads"][i][1][:13] != b["reads"][i][1][:13] for i in range(2))
    ]
    check(not drift["natural"], "changed comparison input")
    return drift


def main(key, root=p.ROOT):
    s, rows, hashes, weights, fit, training = read(root, key)
    cohorts = {
        name: grade(s, pairs, rows[j * 96 : (j + 1) * 96], fit)
        for j, (name, pairs) in enumerate(zip(s.GROUPS, s.samples()[1:], strict=True))
    }
    repeated = {
        k: all(v["verdict"][k] for v in cohorts.values())
        for k in cohorts[s.GROUPS[0]]["verdict"]
    }
    result = {
        "plan": p.frozen()["plan"],
        "hashes": hashes,
        "layers": weights,
        "fit": fit,
        "family": p.FAMILY,
        "cohorts": cohorts,
        "replicated": repeated,
    }
    if key != "conduit":
        _, earlier, hashes, _, other, prior_train = read(root, "conduit")
        check(other == fit and prior_train == training, "changed calibration")
        drift = pairing(rows, earlier)
        result["base_hashes"] = hashes
        result["layout_disagreements"] = drift
        result["matched"] = not any(drift[x] for x in ("formula", "path", "upstream"))
        if key == "aligned":
            first = main("conduit", root)
            original = main("columns", root)
            result["original_hashes"] = original["hashes"]
            result["joint"] = {
                metric: result["matched"]
                and first["replicated"]["concentrated." + metric]
                and original["replicated"]["oriented." + metric]
                and repeated["oriented." + metric]
                for metric in ("margin", "wins")
            }
        else:
            # No joint interpretation is authorized for the failed pairing.
            result["joint"] = None
    return result


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
