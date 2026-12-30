"""Predefined tests on a single set of crossed list identities, positions and cues."""

import hashlib
import json

from experiments.cale import pivot_beacon_report as reader
from experiments.cale import pivot_parallax as p
from experiments.cale import pivot_parallax_data as data
from experiments.cale.causal_stats import check

N = p.NATIVE
ROT = ("", "_plus", "_minus")


class Family:
    def __init__(self):
        self.tests = {}

    def check(self, label, a, b=0):
        check(label not in self.tests, "unique comparison")
        rec = data.s.sign(a > b, a < b, p.FAMILY)
        self.tests[label] = rec
        return rec["pass"]


def describe(v, j):
    return {
        k: int(x[:, j].sum()) if x.dtype == bool else float(x[:, j].mean())
        for k, x in v.items()
    }


def route(f, other, j, valid, matched, paired):
    family = Family()
    arms = f["arms"]

    def metric(k, field="T"):
        return arms[k][field][:, j]

    def front(k, control=None):
        t = metric(k)
        checks = [
            family.check(k + ".overNative", t),
            family.check(k + ".loss", metric(N, "C"), metric(k, "C")),
        ]
        for side in ("plus", "minus"):
            rotation = k + "." + side if control is None else "core." + side + ".7"
            checks.append(family.check(k + "." + side, t, metric(rotation)))
        if not paired:
            checks.append(family.check(k + ".cue", t, other["arms"][k]["T"][:, j]))
            old = other["arms"][N]["C"][:, j]
            checks.append((old & other["arms"][k]["C"][:, j]).sum() >= 0.95 * old.sum())
        return bool(all(checks) and matched[control or k] and valid)

    def reverse(full, rest, back):
        tests = [
            family.check(rest + ".drop", metric(full), metric(rest)),
            family.check(rest + ".correct", metric(rest, "C"), metric(full, "C")),
        ]
        for side in ("plus", "minus"):
            tests.append(
                family.check(rest + "." + side, metric(back + "." + side), metric(rest))
            )
        return valid and matched[back] and all(tests)

    full = front("15")
    core = front("core")
    rescue = reverse("15", "rest", "back")
    held = front("core.7", "core")
    verdict = {
        "full": full,
        "core": core and full,
        "rescue": rescue and full,
        "localized": core and rescue and full,
        "direct": held and core and full,
    }
    coefficient = f["coeff"][:, 0] - f["coeff"][:, 1]
    verdict["aligned"] = family.check("coefficient", coefficient) and valid
    if paired:
        swapped = front("instruction")
        direction = front("signal")
        recovery = reverse("instruction", "remainder", "return")
        cue_delta = (f["coeff"][:, j] - other["coeff"][:, 1 - j]) * (1 - 2 * j)
        interaction = family.check("cue.sign", cue_delta)
        verdict.update(
            instruction=swapped,
            signal=swapped and direction,
            cue_rescue=swapped and recovery,
            cue_path=swapped and direction and recovery,
            cue_sign=valid and interaction,
        )
        family.check("cue.more", metric("signal"), metric("core"))
        family.check("peer.more", metric("core"), metric("signal"))
    return {"tests": family.tests, "verdict": verdict}


def effects(orig, after, j):
    def delta(k, i):
        return orig[k][i, :, j].astype(float) - after[k][i, :, j]

    return {
        "loss": delta("C", 0),
        "suppression": delta("T", 1),
        "recovery": -delta("C", 1),
        "margin": delta("gap", 0),
        "attenuation": delta("gap", 0) - delta("gap", 1),
    }


def response(orig, after, j, dose_ok, valid, direct):
    rec = {}
    raw = None
    for method in data.METHODS:
        group = after[method]
        results = [effects(orig, q, j) for q in group]
        target = results[0]
        test = Family()
        passed = {}
        for k, x in target.items():
            threshold = int(k in ("margin", "attenuation"))
            ok = [test.check(k + ".level", x, threshold)]
            for suffix, q in zip(("plus", "minus"), results[1:], strict=True):
                ok.append(test.check(k + "." + suffix, x, q[k]))
            passed[k] = valid and dose_ok and all(ok)
        if method == "raw":
            raw = target
        else:
            for k in ("suppression", "recovery"):
                passed[k + ".overRaw"] = (
                    test.check(k + ".overRaw", target[k], raw[k]) and valid and dose_ok
                )
        score = direct and passed["attenuation"]
        choice = score and passed["suppression"] and passed["recovery"]
        rec[method] = {
            "score": score,
            "choice": choice,
            "passed": passed,
            "tests": test.tests,
            "means": {k: [float(q[k].mean()) for q in results] for k in target},
            "arms": [
                {
                    state: describe({k: x[i] for k, x in v.items()}, j)
                    for i, state in enumerate(p.STATES)
                }
                for v in group
            ],
        }
    return rec


def asymmetry(f, orig, after, eligible):
    old = orig["C"][0]
    common = f["arms"]["core"]["T"] & orig["T"][1]
    test = Family()
    totals = {}
    gaps = {}
    for method in data.METHODS:
        clean, post = after[method][0]["C"]
        kept = old & clean
        back = common & post
        counts = {"kept": kept, "back": back, "stable": kept & back}
        totals[method] = {key: v.sum(0).tolist() for key, v in counts.items()}
        gaps[method] = {}
        for key, v in counts.items():
            gap = v[:, 0].astype(int) - v[:, 1]
            gaps[method][key] = gap
            test.check(method + "." + key + ".B", gap)
            test.check(method + "." + key + ".D", -gap)
    for key, v in gaps["raw"].items():
        delta = v - gaps["anchor"][key]
        test.check("reduction." + key, delta)
        test.check("increase." + key, -delta)
    passed = {k: eligible and v["pass"] for k, v in test.tests.items()}
    return {
        "common": common.sum(0).tolist(),
        "tests": test.tests,
        "counts": totals,
        "passed": passed,
    }


def controls(f, eligible, doses):
    out = {}
    for target in ("erase", "invert"):
        lost = [data.read(f, target + r, "raw")["lost"] for r in ROT]
        for j, ch in enumerate("BD"):
            family = Family()
            label = target + "." + ch
            ok = [family.check("overZero", lost[0][:, j])]
            for side, v in zip(("plus", "minus"), lost[1:], strict=True):
                ok.append(family.check(side, lost[0][:, j], v[:, j]))
            out[label] = {
                "lost": [int(q[:, j].sum()) for q in lost],
                "tests": family.tests,
                "pass": eligible and doses[target]["usable"] and all(ok),
            }
    return out


def count(node):
    if not isinstance(node, dict):
        return 0
    return sum(len(v) if k == "tests" else count(v) for k, v in node.items())


def main(root=p.ROOT):
    check(
        data.intake.fit.fit(root) == data.intake.fit.read(root)
        and data.intake.fit.read(root)["digest"] == p.ref.CALIBRATION,
        "calibration",
    )
    jobs, meta = data.intake.load(root, p, "parallax", 421, data.validate)
    spec = jobs[0][0]["geometry"]
    check(all(v["geometry"] == spec for job in jobs for v in job), "readout")
    doses = reader.geometry(spec)
    for path in ("pivot-filament-calibration.json", "pivot-parallax-inputs.json"):
        meta["hashes"][path] = hashlib.sha256((root / path).read_bytes()).hexdigest()
    frames = {}
    cells = {}
    compare = {}
    unasked = {}
    for i in range(0, 24, 2):
        pair = [data.align(jobs, k) for k in (i, i + 1)]
        eligible = all(v["eligible"]["eligible"] for v in pair)
        matched = {
            k: all(v["geometry"][k]["group"]["matched"] for v in pair)
            for k in p.CONTROLS
        }
        for a, f in enumerate(pair):
            key = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8 + a]))
            frames[key] = {
                "eligibility": f["eligible"],
                "eligible": eligible,
                "asked": f["asked"],
                "geometry": f["geometry"],
                "matched": matched,
                "scores": {
                    k: {ch: describe(v, j) for j, ch in enumerate("BD")}
                    for k, v in f["arms"].items()
                },
                "coefficient": f["coeff"].mean(0).tolist(),
            }
            if not f["asked"]:
                unasked[key] = controls(f, eligible, doses)
                continue
            orig = data.read(f, "original", "raw")
            edits = {
                dose: {
                    method: [data.read(f, dose + r, method) for r in ROT]
                    for method in data.METHODS
                }
                for dose in doses
            }
            compare[key] = asymmetry(
                f,
                orig,
                edits["erase"],
                eligible and doses["erase"]["usable"] and matched["core"],
            )
            for j, ch in enumerate("BD"):
                cell = route(f, pair[1 - a], j, eligible, matched, i >= 16)
                cell["reader"] = {
                    dose: response(
                        orig,
                        variants,
                        j,
                        doses[dose]["usable"],
                        eligible,
                        cell["verdict"]["direct"],
                    )
                    for dose, variants in edits.items()
                }
                cells[key + "." + ch] = cell
    out = {
        **meta,
        "spec": p.spec(),
        "frames": frames,
        "cells": cells,
        "asymmetry": compare,
        "unasked": unasked,
        "doses": doses,
        "parameter": spec,
    }
    n = count(out)
    check(
        len(cells) == 32
        and len(compare) == 16
        and len(unasked) == 8
        and n == 4448 <= p.FAMILY,
        "inventory",
    )
    return {**out, "count": n}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
