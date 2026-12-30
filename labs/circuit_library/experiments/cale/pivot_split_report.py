"""Score physical loss of the induced increment separately from natural pair swaps."""

import json
import re

import numpy as np

from experiments.cale import pivot_conduit_report as old
from experiments.cale import pivot_split as p
from experiments.cale import pivot_split_replay as replay
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

base = old.base


def read(root, name):
    s = p.Study(name)
    rows, hashes, weights, fit, training = base.read(root, study=s, key=name, width=2)
    w = fit[2]["columns"]
    check(
        set(w) == {"source", *p.BLOCKS, "back"}
        and w["source"] == w["back"]
        and len(set(w.values())) == 5
        and all(re.fullmatch("[0-9a-f]{64}", x) for x in w.values()),
        "projection digest",
    )
    check(
        w["source"]
        == p.preflight.read(root / "pivot-aligned.json")["fit"][2]["selection"][
            "columns"
        ]["source"],
        "projection changed",
    )
    for item in rows:
        check(
            len(item["endpoints"]) == 3
            and all(re.fullmatch("[0-9a-f]{64}", x) for x in item["endpoints"]),
            "endpoints",
        )
        for left, right in (
            p.p.REPLAY["columns"]
            if name == "split"
            else [("clean", "back"), ("full", "repair")]
        ):
            i, j = 4 * s.I[left], 4 * s.I[right]
            for v in item["scores"].values():
                check(v[i : i + 4] == v[j : j + 4], "unrestored score")
        size = 2 if name == "split" else 14
        check(len(item["discarded"]) == 2, "old layout")
        for record, discarded in zip(item["reads"][:2], item["discarded"], strict=True):
            check(
                discarded == [discarded[0]] * size
                and record[1][15 - size : 15] == [record[1][0]] * size,
                "reassigned rows",
            )
            if name == "split":
                check(discarded[0] == record[1][1], "upstream dose")
    return rows, hashes, weights, fit, training


def compare(a, b):
    mismatches = {}
    for k, i, j in (
        ("clean", 0, 0),
        ("natural", 16, 16),
        ("off", 13, 9),
        ("other", 14, 10),
    ):
        mismatches[k] = [
            n
            for n, (x, y) in enumerate(zip(a, b, strict=True))
            if any(
                x["scores"][v][4 * i : 4 * i + 4] != y["scores"][v][4 * j : 4 * j + 4]
                for v in base.KEYS
            )
        ]
    for field in ("endpoints", "upstream"):

        def same(x, y, field=field):
            if field == "endpoints":
                return x[field] == y[field]
            return all(
                t[1][1:13] + d == e and t[1][0] == u[1][0]
                for t, u, d, e in zip(
                    x["reads"][:2],
                    y["reads"][:2],
                    x["discarded"],
                    y["discarded"],
                    strict=True,
                )
            )

        mismatches[field] = [
            n for n, (x, y) in enumerate(zip(a, b, strict=True)) if not same(x, y)
        ]
    check(not mismatches["natural"], "separate batch changed")
    return mismatches


def compare_reduction(rows, repeated):
    layout = []
    for original, rerun in zip(rows, repeated, strict=True):
        remaining = rerun.copy()
        layout.append(remaining.pop("layout"))
        check(remaining == original, "changed repeated data")
    layout = np.asarray(layout)
    d = np.asarray([i["damage"] for i in rows])
    side = np.asarray([i["controls"][1] for i in rows])[..., :2]
    wide = np.stack((np.repeat(d[:, 2:3], 2, axis=1), d[:, 7:9]), -1)
    check(
        layout.shape == (len(rows), 2, 2, 2, 2) and np.array_equal(layout, side),
        "same-shape reduction failed",
    )
    for a in (wide, layout):
        check(
            np.isfinite(a).all()
            and (a >= 0).all()
            and np.array_equal(a, a.astype(np.float32)),
            "non-float32 norm",
        )
    ulp = np.abs(
        wide.astype(np.float32).view(np.int32)
        - layout.astype(np.float32).view(np.int32)
    )
    check(ulp.max() <= 1, "more than one float32 step")
    return layout, {
        "original_bitwise": bool(not ulp.any()),
        "original_mismatched_pairs": np.flatnonzero(ulp.any((1, 2, 3, 4))).tolist(),
        "original_norm_differences": ulp.sum((0, 1, 2, 3)).tolist(),
        "max_absolute": float(np.max(np.abs(wide - layout))),
        "max_float32_steps": int(ulp.max()),
        "compared": int(ulp.size),
        "same_shape_exact": True,
        "original_records_repeated_exactly": True,
    }


def geometry(s, rows, fit, layout=None):
    if s.name == "split":
        return old.geometry(s, rows, fit)
    m = np.asarray([[d[1] for d in r["reads"]] for r in rows])
    check(
        m.shape == (96, 6, 16, 2, 2, 3)
        and np.isfinite(m).all()
        and not m[..., [0, 2]].any()
        and (m[..., 1] > 0).all(),
        "changed intact filter",
    )
    d = np.array([r["damage"] for r in rows])
    check(
        d.shape == (96, 16, 2, 2)
        and np.isfinite(d).all()
        and (d >= 0).all()
        and not d[:, [0, 14, 15]].any()
        and np.array_equal(d[:, 1], d[:, 13]),
        "restored swap",
    )
    side = np.array([r["controls"] for r in rows])
    check(side.shape == (96, 2, 2, 2, 2, 5), "rotation data")
    before, after = side[:, 0], side[:, 1]
    first, valid = old.prior.control(before), old.prior.control(after)
    if layout is None:
        layout = np.stack((np.repeat(d[:, 2:3], 2, axis=1), d[:, 7:9]), -1)
    check(
        np.array_equal(before[..., [0, 3]], after[..., [0, 3]])
        and np.array_equal(before[first], after[first])
        and np.array_equal(before[~valid], after[~valid])
        and np.array_equal(after[..., :2], layout),
        "matched turns",
    )
    sizes = d[:, [1, 2, 3, 4, 5, 6, 9, 10, 11, 12]]
    return {
        "bad": [0, 0],
        "missing": (sizes <= 0).sum((0, 1, 2)).tolist(),
        "controls": {
            "first_bad": (~first).sum((0, 1, 2)).tolist(),
            "final_bad": (~valid).sum((0, 1, 2)).tolist(),
            "min_direction": after[..., 4].min((0, 1, 2)).tolist(),
            "mean_damage": {k: d[:, i].mean((0, 1)).tolist() for k, i in s.I.items()},
        },
    }


def terms(s, x):
    tests = {}
    for role in range(2):
        for key, metric in (("pair", "margin"), ("donor", "wins")):

            def add(name, v, role=role, metric=metric):
                tests[f"{name}.{role}.{metric}"] = (v, 0)

            arms = (*s.ARMS, "natural")
            z = {name: x[key][:, i, role] for i, name in enumerate(arms)}
            if s.name == "split":
                full = z["open"] - z["rest"]
                loss = {k: full - (z[k + ".open"] - z[k + ".rest"]) for k in p.BLOCKS}
                add("full", full[:, 1])
                main = loss["off"]
                add("loss", main[:, 1])
                add("half", (2 * main - full)[:, 1])
                add("contrast", (main - loss["other"])[:, 1])
                add("cue", main[:, 1] - main[:, 0])
                for k in ("h18", "h19"):
                    add(k, loss[k][:, 1])
                diff = loss["h18"] - loss["h19"]
                interaction = main - loss["h18"] - loss["h19"]
                add("18larger", diff[:, 1])
                add("19larger", -diff[:, 1])
                add("superadditive", interaction[:, 1])
                add("subadditive", -interaction[:, 1])
                ablate, alt = "native.off", "native.other"
            else:
                full = z["full"] - z["clean"]
                add("full", full[:, 1])
                for k, change in (
                    ("keep", z["pair"] - z["clean"]),
                    ("remove", z["full"] - z["complement"]),
                ):
                    add(k, change[:, 1])
                    add(k + ".half", (2 * change - full)[:, 1])
                    for ctrl in ("turn", "reverse", "other"):
                        add(k + "." + ctrl, (change - (z[ctrl] - z["clean"]))[:, 1])
                    add(k + ".cue", change[:, 1] - change[:, 0])
                for k in ("h18", "h19"):
                    add(k, (z[k] - z["clean"])[:, 1])
                ablate, alt = "off", "alt"
            own = {
                name: x["own_gap" if metric == "margin" else "own"][:, i, role]
                for i, name in enumerate(arms)
            }
            for cue in (0, 1):
                for ref in ("clean", "natural", alt):
                    add(f"native{cue}." + ref, (own[ref] - own[ablate])[:, cue])
                if s.name == "exchange":
                    for head in ("off18", "off19"):
                        for ref in ("clean", "natural"):
                            add(f"{head}.{cue}." + ref, (own[ref] - own[head])[:, cue])
    check(
        len(tests) == (68 if s.name == "split" else 116) and 2 * (68 + 116) <= p.FAMILY,
        "test budget",
    )
    return tests


def verdict(s, gate, geom, tests):
    native = all(v["pass"] for values in gate.values() for v in values)
    valid = [native and not geom["bad"][i] and not geom["missing"][i] for i in (0, 1)]
    out = {"baseline": native, "valid": valid[1]}
    for metric in ("margin", "wins"):

        def passes(*names, metric=metric):
            return all(
                tests[f"{k}.{r}.{metric}"]["pass"] for k in names for r in (0, 1)
            )

        def record(k, yes, metric=metric):
            out[k + "." + metric] = bool(yes)

        ok = valid[1] and passes("full")
        record("full", ok)
        for head in ("h18", "h19"):
            record(head, ok and passes(head))
        if s.name == "split":
            core = ok and passes("loss", "half", "contrast")
            record("loss", ok and passes("loss"))
            record("direct", ok and passes("contrast"))
            record("majority", ok and passes("half"))
            record("cue", core and valid[0] and passes("cue"))
            for k in ("18larger", "19larger", "superadditive", "subadditive"):
                record(k, ok and passes(k))
            alt = "native.other"
        else:
            controls = not geom["controls"]["final_bad"][1]
            pos = ok and passes("keep", "remove")
            majority = pos and passes("keep.half", "remove.half")
            matched = (
                pos
                and controls
                and passes(
                    *(
                        k + "." + c
                        for k in ("keep", "remove")
                        for c in ("turn", "reverse", "other")
                    )
                )
            )
            core = majority and matched
            record("positive", pos)
            record("majority", majority)
            record("controlled", matched)
            record("cue", core and valid[0] and passes("keep.cue", "remove.cue"))
            alt = "alt"
        record("primary", core)
        for cue in (0, 1):
            refs = ("clean", "natural", alt)
            record(
                f"native{cue}",
                valid[cue] and passes(*(f"native{cue}." + k for k in refs)),
            )
            if s.name == "exchange":
                for head in ("off18", "off19"):
                    record(
                        f"{head}.{cue}",
                        valid[cue]
                        and passes(*(f"{head}.{cue}." + k for k in refs[:2])),
                    )
    return out


def grade(s, pairs, rows, fit, layout=None):
    x = old.outcome(pairs, rows)
    arms = (*s.ARMS, "natural")
    gate = base.native_gates(x, arms)
    geom = geometry(s, rows, fit, layout)
    tests = trio_stats.evaluate(terms(s, x), family=p.FAMILY)
    scores = base.summarized({k: v for k, v in x.items() if k != "pair"}, arms)
    for i, name in enumerate(arms):
        scores[name]["L"] = x["pair"][:, i].mean(0).tolist()
        scores[name]["ties"] = sum(
            1
            for row in rows
            for a, b in row["scores"]["values"][4 * i : 4 * i + 4]
            if a == b
        )
    return {
        "gate": gate,
        "geometry": geom,
        "scores": scores,
        "tests": tests,
        "verdict": verdict(s, gate, geom, tests),
    }


def main(root=p.ROOT):
    out = {"plan": p.frozen()["plan"], "family": p.FAMILY}
    data = {k: read(root, k) for k in p.GROUPS}
    check(data["split"][2:] == data["exchange"][2:], "calibration changed")
    again = base.read(root, study=replay.Study(), key="replay", width=2)
    check(data["exchange"][2:] == again[2:], "changed replay calibration")
    layout, audit = compare_reduction(data["exchange"][0], again[0])
    out["numerical_replay"] = {
        "plan": p.lab_plan.digest(replay.AUDIT),
        "hashes": again[1],
        **audit,
    }
    out["weights"], out["fit"] = data["split"][2:4]
    drift = compare(data["split"][0], data["exchange"][0])
    out["mismatches"] = drift
    out["matched"] = not (drift["upstream"] or drift["endpoints"])
    for key, (rows, hashes, *_) in data.items():
        s = p.Study(key)
        cohorts = {
            group: grade(
                s,
                pairs,
                rows[i * 96 : (i + 1) * 96],
                out["fit"],
                layout[i * 96 : (i + 1) * 96] if key == "exchange" else None,
            )
            for i, (group, pairs) in enumerate(
                zip(s.GROUPS, s.samples()[1:], strict=True)
            )
        }
        repeat = {
            k: all(v["verdict"][k] for v in cohorts.values())
            for k in cohorts[s.GROUPS[0]]["verdict"]
        }
        out[key] = {"hashes": hashes, "cohorts": cohorts, "repeated": repeat}
    out["joint"] = {
        name + "." + metric: out["matched"]
        and all(out[key]["repeated"][name + "." + metric] for key in p.GROUPS)
        for name in ("primary", "native0", "native1", "cue")
        for metric in ("margin", "wins")
    }
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
