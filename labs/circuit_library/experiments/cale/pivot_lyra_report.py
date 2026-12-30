"""Analyze a full position by displacement crossover and fixed protected rows."""

import json

from experiments.cale import pivot_lyra as p
from experiments.cale import pivot_lyra_data as data
from experiments.cale import pivot_parallax_report as old
from experiments.cale.causal_stats import check

N = p.NATIVE


class Family:
    def __init__(self):
        self.tests = {}

    def test(self, name, a, b=0):
        check(name not in self.tests, "duplicate comparison")
        record = data.d.s.sign(a > b, a < b, p.FAMILY)
        self.tests[name] = record
        return record["pass"]

    def both(self, key, a, b):
        x = self.test(key + ".more", a, b)
        self.test(key + ".less", b, a)
        return x


def tag(i):
    return ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8]))


def ready(group):
    return all(f["eligible"]["eligible"] for f in group)


def rotations(group):
    return {
        k: all(f["geometry"][k]["group"]["matched"] for f in group) for k in p.CONTROLS
    }


def route(x, other, j):
    test = Family()
    a = x["arms"]
    matched = rotations((x, other))
    eligible = ready((x, other))
    verdict = {}
    for key in ("15", "core", "core.7", "match", "match.7"):
        arm = a[key]
        t = arm["T"][:, j]
        root = key.split(".")[0]
        tests = [
            test.test(key + ".native", t),
            test.test(key + ".loss", a[N]["C"][:, j], arm["C"][:, j]),
        ]
        for side in ("plus", "minus"):
            r = root + "." + side + (".7" if key.endswith(".7") else "")
            tests.append(test.test(key + "." + side, t, a[r]["T"][:, j]))
        if not other["asked"]:
            before = other["arms"][N]["C"][:, j]
            after = other["arms"][key]
            tests.append(test.test(key + ".unasked", t, after["T"][:, j]))
            tests.append((after["C"][:, j] & before).sum() >= 0.95 * before.sum())
        ok = eligible and matched[root] and all(tests)
        if root == "match":
            ok = ok and x["length"]["ok"]
        elif root == "core":
            ok = ok and verdict["15"]
        if key.endswith(".7"):
            ok = ok and verdict[root]
        verdict[key] = bool(ok)
    rest = a["rest"]
    tests = [
        test.test("rest.drop", a["15"]["T"][:, j], rest["T"][:, j]),
        test.test("rest.wins", rest["C"][:, j], a["15"]["C"][:, j]),
    ]
    for k in ("plus", "minus"):
        tests.append(test.test("rest." + k, a["back." + k]["T"][:, j], rest["T"][:, j]))
    verdict["rescue"] = verdict["15"] and matched["back"] and all(tests)
    verdict["localized"] = verdict["rescue"] and verdict["core"]
    return {"verdict": verdict, "tests": test.tests}


def position(last, first, j, vl, vf, eligible):
    test = Family()
    length = test.both("length", abs(last["step"][:, j]), abs(first["step"][:, j]))
    out = {}
    for path, k in data.PATHS.items():
        m = k.replace("core", "match")
        ll, lf, ff, fl = [
            x["arms"][arm]["T"][:, j]
            for x, arm in ((last, k), (last, m), (first, k), (first, m))
        ]

        def contrast(key, a, b, path=path):
            return test.both(path + "." + key, a, b)

        nat = contrast("natural", ll, ff)
        longer = contrast("at_last", ll, fl)
        shorter = contrast("at_first", lf, ff)
        a = contrast("within_last", ll, lf)
        b = contrast("within_first", fl, ff)
        out[path] = {
            "natural": eligible and nat and vl[k],
            "position": eligible and longer and shorter and vl[k] and vl[m],
            "magnitude": eligible and length and a and b and vl[k] and vf[m],
            "counts": [int(x.sum()) for x in (ll, lf, fl, ff)],
        }
    return {"paths": out, "tests": test.tests, "eligible": eligible}


def metrics(baseline, y, j):
    old_c = baseline["C"][:, :, j]
    current = y["C"][:, :, j]
    keep = old_c[0] & current[0]
    out = {"loss": old_c[0].astype(int) - current[0]}
    retained = {"kept": keep}
    gap = baseline["gap"][:, :, j] - y["gap"][:, :, j]
    for i, path in enumerate(p.STATES[1:], 1):
        t = baseline["T"][i, :, j]
        out[path + ".suppress"] = t.astype(int) - y["T"][i, :, j]
        out[path + ".recover"] = current[i].astype(int) - old_c[i]
        out[path + ".response"] = gap[0] - gap[i]
        retained[path] = t & current[i] & keep
    return out, retained, gap[0]


def reader(cell, original, edits, j, doses, eligible):
    result = {}
    for key in p.TREATMENTS:
        test = Family()
        group = [edits[key + k] for k in p.SUFFIXES]
        y = group[0]
        vals = [metrics(original, v, j) for v in group]
        effects, keep, gap = vals[0]
        base = doses[key]["usable"] and eligible
        passed = {}
        for label, a in effects.items():
            signs = [test.test(label + ".level", a, int(label.endswith(".response")))]
            for side, v in zip(("plus", "minus"), vals[1:], strict=True):
                signs.append(test.test(label + "." + side, a, v[0][label]))
            passed[label] = base and all(signs)
        if not key.startswith("original_axis."):
            raw = "original_axis." + key[-1]
            old_keep = metrics(original, edits[raw], j)[1]
            for label, val in keep.items():
                positive = test.both(label + ".vs_original", val, old_keep[label])
                passed[label + ".improved"] = positive and base and doses[raw]["usable"]
        intact = int(keep["kept"].sum())
        retained = intact >= 0.95 * int(original["C"][0, :, j].sum())
        stable = int((abs(gap) <= 1).sum())
        paths = {}
        for i, path in enumerate(p.STATES[1:], 1):
            moved = original["T"][i, :, j]
            count = int((moved & y["C"][i, :, j]).sum())
            valid = cell["verdict"][data.PATHS[path]] and base
            score = valid and passed[path + ".response"]
            restored = (
                score and passed[path + ".suppress"] and passed[path + ".recover"]
            )
            success = restored and retained
            paths[path] = {
                "score": score,
                "choice": restored,
                "protected": success,
                "strong": success
                and stable >= 0.9 * 96
                and count >= 0.95 * int(moved.sum()),
                "restored": count,
                "kept_and_restored": int(keep[path].sum()),
            }
        result[key] = {
            "tests": test.tests,
            "passed": passed,
            "retained": retained,
            "kept": intact,
            "stable": stable,
            "mean_abs_drift": float(abs(gap).mean()),
            "paths": paths,
            "means": {k: [float(v[0][k].mean()) for v in vals] for k in effects},
            "outcomes": [
                {
                    state: old.describe({k: z[i] for k, z in v.items()}, j)
                    for i, state in enumerate(p.STATES)
                }
                for v in group
            ],
        }
    return result


def main(root=p.ROOT):
    all_frames, meta = data.load(root)
    frames = {}
    cells = {}
    unasked = {}
    contrasts = {}
    for i, f in enumerate(all_frames):
        key = tag(i)
        opposite = all_frames[i ^ 1]
        eligible = ready((f, opposite))
        frames[key] = {
            "baseline": f["eligible"],
            "eligible": eligible,
            "rotations": rotations((f, opposite)),
            "length": f["length"],
            "geometry": f["geometry"],
            "scores": {
                k: {ch: old.describe(v, j) for j, ch in enumerate("BD")}
                for k, v in f["arms"].items()
            },
        }
        edits = {m: data.reader(f, m) for m in p.READERS if m != "restore"}
        for j, ch in enumerate("BD"):
            endpoint = key + "." + ch
            if not f["asked"]:
                unasked[endpoint] = {}
                for name in p.TREATMENTS:
                    x = [edits[name + s]["lost"][:, j] for s in p.SUFFIXES]
                    family = Family()
                    signs = [
                        family.test("level", x[0]),
                        family.test("plus", x[0], x[1]),
                        family.test("minus", x[0], x[2]),
                    ]
                    unasked[endpoint][name] = {
                        "tests": family.tests,
                        "loss": [int(v.sum()) for v in x],
                        "pass": eligible
                        and meta["doses"][name]["usable"]
                        and all(signs),
                    }
                continue
            cell = route(f, opposite, j)
            cell["reader"] = reader(
                cell, edits["original"], edits, j, meta["doses"], eligible
            )
            cells[endpoint] = cell
    for i in (*range(1, 8, 2), *range(17, 24, 2)):
        k = p.partner(i)
        last, first = all_frames[i], all_frames[k]
        group = [all_frames[m] for m in (i, i ^ 1, k, k ^ 1)]
        eligible = (
            ready(group)
            and all(rotations(group)[key] for key in ("match", "core"))
            and last["length"]["ok"]
            and first["length"]["ok"]
        )
        for j, ch in enumerate("BD"):
            l, r = tag(i) + "." + ch, tag(k) + "." + ch
            contrasts[l] = position(
                last, first, j, cells[l]["verdict"], cells[r]["verdict"], eligible
            )
    out = {
        **meta,
        "frames": frames,
        "cells": cells,
        "unasked": unasked,
        "comparisons": contrasts,
    }
    n = old.count(out)
    check(
        len(cells) == 32
        and len(contrasts) == 16
        and len(unasked) == 16
        and n == 8112 <= p.FAMILY,
        "inventory",
    )
    return {**out, "count": n}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
