"""Validate dose symmetry, source selection, final-row repairs and strict wins."""

import json

import numpy as np

from experiments.cale import pivot_axis_report as r
from experiments.cale import pivot_locus_report as previous
from experiments.cale import pivot_stride as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check


def geometry(study, rows, fit):
    I = study.I
    m = np.array([[z[1] for z in t["reads"]] for t in rows])
    check(m.shape == (96, 6, 16, 2, 2, 3) and np.isfinite(m).all(), "movement audit")
    n, base, along = np.moveaxis(m, -1, 0)
    check(
        (base > 0).all()
        and (abs(along) <= n + 1e-5).all()
        and not n[:, :, [0, 15]].any(),
        "movement length",
    )
    # The calibration span is the same for both roles, both cues and every context of that pair.
    means = np.array([q["means"] for q in fit])
    span = (means[..., 0] - means[..., 1]).T.repeat(24, axis=0)
    check(span.shape == (96, 6) and (span > 0).all(), "span")
    report = {}
    for k, amount in (("equal", 1), ("high", 1.5), ("half", 0.5), ("preset", 1)):
        if k not in I:
            continue
        ix = I[k]
        a, b, c = (w[:, :, ix] for w in (n, base, along))
        ratio = (
            np.linalg.norm(c, axis=1)
            / np.linalg.norm(span * amount, axis=1)[:, None, None]
        )
        # Small components contribute to the aggregate size, even if too small for a cosine gate.
        bad = ((a >= 0.02 * b) & (c < 0.8 * a)).any(axis=1) | (c[:, 2] <= 0)
        if k in ("equal", "high"):
            bad |= abs(ratio - 1) > 0.02
        report[k] = [
            {
                "bad": int(bad[..., cue].sum()),
                "min": float(ratio[:, :, cue].min()),
                "max": float(ratio[:, :, cue].max()),
                "bt": ratio[:24, :, cue].mean(0).tolist(),
                "bt_diff": float(np.abs(np.diff(ratio[:24, :, cue], axis=1)).max()),
            }
            for cue in (0, 1)
        ]
    check(not n[:, 2, I["rest"]].any(), "rest edited at 34")
    outside = [0, 1, 3, 4, 5]
    companion = ["rest"] + (
        ["add.rotate", "add.other"] if study.key == "stride" else []
    )
    ix = [I[k] for k in companion]
    a, b, c = (w[:, outside][:, :, ix] for w in (n, base, along))
    bad = (a >= 0.02 * b) & (c < 0.8 * a)
    report["companions"] = [{"bad": int(bad[..., cue].sum())} for cue in (0, 1)]
    ctrl = {}
    if study.key == "stride":
        check(not n[:, [0, 1, 3, 4, 5], I["focus"]].any(), "focus edited outside 34")
        for j, layer in enumerate(p.LAYERS):
            sets = ["equal", "high"] + (["add"] if layer == 34 else [])
            before, after = (
                np.array([row["reads"][j][k] for row in rows]) for k in [2, 3]
            )
            check(
                before.shape == after.shape == (96, 2 * len(sets), 2, 2, 5)
                and np.array_equal(before[..., [0, 3]], after[..., [0, 3]]),
                "control design",
            )
            initial, ok = previous.control(before), previous.control(after)
            check(
                np.array_equal(before[initial], after[initial])
                and np.array_equal(before[~ok], after[~ok]),
                "control rematch",
            )
            for b, k in enumerate(sets):
                sl = slice(b * 2, b * 2 + 2)
                a = after[:, sl]
                ix = [I[k + "." + tag] for tag in p.prior.CONTROL]
                ref = I[k if k != "add" else "equal"]
                check(
                    (a[..., 0] == n[:, j, ref, None]).all()
                    and np.array_equal(a[..., 1], n[:, j, ix])
                    and np.array_equal(a[..., 2], abs(along[:, j, ix]))
                    and np.array_equal(a[..., 3], base[:, j, ix]),
                    "unmatched audit",
                )
                ctrl.setdefault(k, []).append((initial[:, sl], ok[:, sl], a[..., 4]))
    else:
        for j, layer in enumerate(p.LAYERS):
            for k in study.ARMS[3:-1]:
                # Earlier positions, hence each dose, inherit only the source chosen at that layer.
                anchor = "equal" if layer < 34 or p.reads(k, layer) else "rest"
                check(np.array_equal(m[:, j, I[k]], m[:, j, I[anchor]]), "source audit")
    controls = {}
    for k, items in ctrl.items():
        first, last, cos = [np.concatenate(a, axis=1) for a in zip(*items, strict=True)]
        controls[k] = [
            {
                "n": int(last[..., cue].size),
                "bad": int((~last[..., cue]).sum()),
                "initial": int((~first[..., cue]).sum()),
                "min_cos": float(cos[..., cue].min()),
            }
            for cue in [0, 1]
        ]
    return {"movements": report, "controls": controls}


def trajectories(study, rows):
    check(
        all([x[0] for x in t["lens"]] == list(range(32, 40)) for t in rows),
        "lens layers",
    )
    lens = np.asarray([[x[1] for x in t["lens"]] for t in rows])
    check(
        lens.shape == (96, 8, 16, 2, 2, 2)
        and np.isfinite(lens).all()
        and np.array_equal(lens[:, :, 0], lens[:, :, 15]),
        "lens shape or repair",
    )
    for v, t in zip(lens, rows, strict=True):
        idx = [ord(c) - 65 for c in p.PAIRS[t["group"]]]
        saved = np.array(t["scores"]["letters"])[:64, idx].reshape(16, 2, 2, 2)
        check(np.array_equal(v[-1], saved), "final readout")
    signed = (lens[..., 1] - lens[..., 0]) * np.array([1, -1])[:, None]
    if study.key == "reread":
        check(
            all([x[0] for x in t["recovery"]] == list(p.TIMES) for t in rows),
            "repair layers",
        )
        repair = np.array([[x[1] for x in t["recovery"]] for t in rows])
        check(
            repair.shape == (96, 6, 2, 2)
            and (repair >= 0).all()
            and np.isfinite(repair).all(),
            "repair size",
        )
        for j in p.TIMES:
            for name, ref in (("only", "rest"), ("cut", "equal")):
                check(
                    np.array_equal(
                        lens[:, : j - 32, study.I[f"{name}{j}"]],
                        lens[:, : j - 32, study.I[ref]],
                    ),
                    "premature read",
                )
        damage = (repair[..., 1] > 0).sum(0).tolist()
    else:
        damage = []
    return signed, damage


def pair_tests(study, x):
    """All units are matched by the non-target prefix, across both roles."""
    tests = {}

    def put(name, y, kind="margin"):
        diff = y[:24, 0] - y[:24, 1]
        for k, sign in (("forward", 1), ("reverse", -1)):
            tests[f"{name}.{k}.{kind}"] = (sign * diff, 0)

    z = x["pair"][..., -1]
    a = z[:, study.I["equal"]]
    put("initial", z[:, 0])
    put("final", a)
    put("response", a - z[:, 0])
    put("winner", x["donor"][:, study.I["equal"], :, 1], "wins")
    if study.key == "reread":
        for j in p.TIMES:
            put(f"only{j}", z[:, study.I[f"only{j}"]] - z[:, study.I["rest"]])
            put(f"cut{j}", a - z[:, study.I[f"cut{j}"]])
    return tests


def terms(study, x):
    tests = {}
    arms = (*study.ARMS, "natural")
    stride = study.key == "stride"
    for r0 in (0, 1):
        for k in ("pair", "donor", "loss") if stride else ("pair", "donor"):
            suffix = "margin" if k == "pair" else k
            y = x[k][:, :, r0]
            z = dict(zip(arms, y[:, :, 1].T, strict=True))

            def add(name, delta, r0=r0, suffix=suffix):
                tests[f"{name}.{r0}.{suffix}"] = (delta, 0)

            if stride:
                for site in ("equal", "high"):
                    for ref in ("clean", "natural", "self", "mid"):
                        add(site + "." + ref, z[site] - z[ref])
                    add(
                        site + ".matched",
                        z[site] - np.maximum(z[site + ".rotate"], z[site + ".other"]),
                    )
                    add(
                        "cue." + site,
                        z[site] - z["clean"] - (y[:, study.I[site], 0] - y[:, 0, 0]),
                    )
                for a, b in (("half", "clean"), ("equal", "half"), ("high", "equal")):
                    add("ordered." + a, z[a] - z[b])
                add(
                    "increment.matched",
                    z["equal"] - np.maximum(z["add.rotate"], z["add.other"]),
                )
            else:
                for j in p.TIMES:
                    near = j ^ 1
                    add(f"only{j}.base", z[f"only{j}"] - z["rest"])
                    add(f"only{j}.direct", z[f"only{j}"] - z[f"only{near}"])
                    add(f"cut{j}.base", z["equal"] - z[f"cut{j}"])
                    add(f"cut{j}.direct", z[f"cut{near}"] - z[f"cut{j}"])
            add("increment.rest", z["equal"] - z["rest"])
    check(len(tests) == (102 if stride else 100), "test count")
    return tests


def verdict(study, gates, geometry, tests, damage):
    def passed(prefixes, metric):
        items = [
            v["pass"]
            for k, v in tests.items()
            if k.startswith(prefixes) and k.endswith("." + metric)
        ]
        check(items, "missing terms")
        return all(items)

    native = all(v["pass"] for group in gates.values() for v in group)
    stride = study.key == "stride"
    dose = geometry["movements"]
    controls = geometry["controls"]

    def valid(k, cue=1):
        return (
            native
            and not dose[k][cue]["bad"]
            and (not stride or not controls[k][cue]["bad"])
        )

    out = {"native": native, "equal_size": valid("equal")}
    for metric in ("margin", "donor", "loss") if stride else ("margin", "donor"):
        out[f"increment.{metric}"] = (
            valid("equal")
            and not dose["companions"][1]["bad"]
            and (not stride or not controls["add"][1]["bad"])
            and passed("increment.", metric)
        )
        if stride:
            for key in ("equal", "high"):
                out[f"{key}.{metric}"] = valid(key) and passed(key + ".", metric)
                out[f"{key}.cue.{metric}"] = (
                    out[f"{key}.{metric}"]
                    and valid(key, 0)
                    and passed("cue." + key + ".", metric)
                )
            out[f"ordered.{metric}"] = (
                valid("equal")
                and valid("high")
                and not dose["half"][1]["bad"]
                and passed("ordered.", metric)
            )
        else:
            for i in p.TIMES:
                out[f"route{i}.{metric}"] = (
                    out["increment." + metric]
                    and min(damage[i - 34]) > 0
                    and passed((f"only{i}.", f"cut{i}."), metric)
                )
    return out


def analyze(study, pairs, rows, fit):
    signed, damage = trajectories(study, rows)
    geom = geometry(study, rows, fit)
    arms = (*study.ARMS, "natural")
    raw = [t["scores"] for t in rows]
    x = r.decode(pairs, raw)
    gates = r.native_gates(x, arms)
    letters = np.array([t["letters"] for t in raw]).reshape(96, 17, 2, 2, 26)
    target = np.array([[ord(w[-1]) - 65 for w in pair] for pair in pairs])
    selected = np.take_along_axis(letters, target[:, None, :, None, None], axis=-1)[
        ..., 0
    ]
    other = np.take_along_axis(letters, target[:, None, ::-1, None, None], axis=-1)[
        ..., 0
    ]
    x["pair"] = other - selected
    x["loss"] = 1 - x["own"]
    check(np.array_equal(x["pair"][:, :16], signed[:, -1]), "wrong letter identity")
    return x, gates, geom, signed, damage


def grade(study, pairs, rows, fit):
    x, gates, geom, signed, damage = analyze(study, pairs, rows, fit)
    arms = (*study.ARMS, "natural")
    main = terms(study, x)
    bt = pair_tests(study, x)
    check(
        len(main) + len(bt) == (110 if study.key == "stride" else 132)
        and 2 * (110 + 132) <= p.FAMILY,
        "joint multiplicity",
    )
    tests = trio_stats.evaluate(main, family=p.FAMILY)
    special = trio_stats.evaluate(bt, family=p.FAMILY, strata=1)
    out = verdict(study, gates, geom, tests, damage)
    for k, v in special.items():
        out["bt." + k] = (
            out["native"] if k.startswith("initial.") else out["equal_size"]
        ) and v["pass"]
    return {
        "gate": gates,
        "geometry": geom,
        "recovery": damage,
        "verdict": out,
        "tests": tests,
        "bt_tests": special,
        "scores": r.summarized(
            {k: v for k, v in x.items() if k not in ("pair", "loss")}, arms
        ),
        "breakdown": {
            k: {
                "pair": x["pair"][:, j, :, 1].reshape(4, 24, 2).mean(1).tolist(),
                "wins": x["donor"][:, j, :, 1].reshape(4, 24, 2).sum(1).tolist(),
                "gain": (x["pair"][:, j, :, 1] - x["pair"][:, 0, :, 1])
                .reshape(4, 24, 2)
                .mean(1)
                .tolist(),
            }
            for j, k in enumerate(arms)
        },
        "lens": {
            k: signed[:, :, j, :, 1].reshape(4, 24, 8, 2).mean(1).tolist()
            for j, k in enumerate(study.ARMS)
        },
    }


def main(key, root=p.ROOT):
    study = p.Study(key)
    rows, hashes, weights, fit, training = r.read(
        root, study=study, key=key, width=4 if key == "stride" else 2
    )
    if key == "reread":
        old = p.preflight.read(root / "pivot-328/stride-0.json")
        check(old["fit"] == fit and old["natural"][:4] == training, "changed basis")
    inputs = study.samples()[1:]
    panels = {
        name: grade(study, inputs[i], rows[96 * i : 96 * (i + 1)], fit)
        for i, name in enumerate(study.GROUPS)
    }
    replicated = {
        k: all(v["verdict"][k] for v in panels.values())
        for k in panels[study.GROUPS[0]]["verdict"]
    }
    result = {
        "hashes": hashes,
        "plan": p.frozen()["plan"],
        "family": p.FAMILY,
        "fit": fit,
        "layers": weights,
        "cohorts": panels,
        "replicated": replicated,
    }
    if key == "reread":
        # Read the original scores rather than trusting an unverified positive summary.
        a = main("stride", root)
        result["stride_hashes"] = a["hashes"]
        result["joint"] = {
            f"{j}.{metric}": a["replicated"]["increment." + metric]
            and replicated[f"route{j}.{metric}"]
            for j in p.TIMES
            for metric in ("margin", "donor")
        }
    return result


if __name__ == "__main__":
    import sys

    print(json.dumps(main(sys.argv[1]), indent=2, allow_nan=False))
