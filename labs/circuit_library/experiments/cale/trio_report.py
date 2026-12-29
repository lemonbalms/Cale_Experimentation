"""Separate route, projected content, and score-preservation tests for 237 and 238."""

import json

import numpy as np

from experiments.cale import lab_plan, limb_report, preflight, trio_stats
from experiments.cale import trio_data as data
from experiments.cale import trio_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def contrasts(z, y):
    new = {k: strength(a, y[:, 1]) for k, a in z.items()}
    old = {k: strength(a, y[:, 0]) for k, a in z.items()}
    terms = {}

    def pair(name, table, a, b=None):
        for metric in ("choice", "margin"):
            key = name + "." + metric
            check(key not in terms, "duplicate contrast")
            effect = table[a][metric] - (table[b][metric] if b else 0)
            terms[key] = (effect, 0)

    def win(k):
        return new[k]["choice"] > 0

    def orig(k):
        return old[k]["choice"] > 0

    endpoints = orig("l") & win("u1")
    bypass = endpoints & win("cut.pair")
    strict = endpoints & win("pass.triple") & orig("cut.triple")
    marks = {
        "switched": endpoints,
        "bypass": bypass,
        "restored": bypass & orig("cut.triple"),
        "still_new": bypass & win("cut.triple"),
        "strict": strict,
        "pair_only": endpoints & win("pass.pair") & orig("cut.pair"),
        "triple_incomplete": endpoints & ~strict,
        "lost_when_35_closed": win("cut.pair") & ~win("cut.triple"),
        "gained_when_35_closed": ~win("cut.pair") & win("cut.triple"),
    }
    pair("site.old", old, "l")
    pair("site.new", new, "u1")
    pair("third.closed", new, "pass.35", "l")
    pair("third.open", new, "cut.pair", "cut.triple")
    terms["coverage.strict"] = (strict.astype(int), 0.60)
    agreement = {}
    for mode, base, table in (("pass", "l", new), ("cut", "u1", old)):
        label = mode + "."
        joint = label + "triple"
        pair("joint." + mode, table, joint)
        pair("joint." + mode + ".gain", table, joint, base)
        for other in (*p.OTHER, *p.ROTATIONS):
            pair(f"control.{mode}.{other}", table, joint, label + other)
        q = label + "proj."
        for role in ("k", "v"):
            pair(f"{role}.{mode}.change", table, q + role, base)
            for suffix in ("late", "rot0", "rot1", "wrong"):
                pair(f"{role}.{mode}.{suffix}", table, q + role, q + role + suffix)
        for name, a, b in (
            ("dominance", "v", "k"),
            ("all_three", "vvv", "kkk"),
            ("last_read", "bbv", "bbk"),
        ):
            pair(f"{name}.{mode}", table, q + a, q + b)
        for span, a, b in (("pair", "v", "b"), ("triple", "vvv", "bbb")):
            va, full = table[q + a], table[q + b]
            loss = full["margin"] - va["margin"]
            lost = (full["choice"] > 0) & (va["choice"] < 0)
            ok = (loss <= 1) & ~lost
            marks[span + "." + mode] = ok
            agreement[span + "." + mode] = {
                "exact": int((z[q + a] == z[q + b]).all(1).sum()),
                "within_one": int((loss <= 1).sum()),
                "lost_win": int(lost.sum()),
                "mean_loss": round(float(loss.mean()), 8),
                "worst_loss": float(loss.max()),
            }
    for span in ("pair", "triple"):
        mask = marks[span + ".pass"] & marks[span + ".cut"]
        marks[span + ".both"] = mask
        terms["preserve." + span] = (mask.astype(int), 0.80)
    counts = {"all": {k: int(x.sum()) for k, x in marks.items()}}
    for a, b in p.PAIRS:
        mask = (y[:, 0] == ord(a) - 65) & (y[:, 1] == ord(b) - 65)
        check(mask.sum() == 16, "balance")
        counts[a + b] = {k: int(x[mask].sum()) for k, x in marks.items()}
    return terms, counts, agreement


def diagnostics(rows, y):
    logs = [r["checks"] for r in rows]
    result = {}
    for r, t in zip(logs, y, strict=True):
        pair = "".join(chr(65 + int(v)) for v in t[:2])
        check(r["wrong_pair"] == p.old.old.previous.WRONG[pair], "wrong endpoint")
    for i in p.TARGET:
        for mode in p.MODES:
            name = f"{mode}.{i}"
            items = [r[name] for r in logs]
            err = np.array([r["error"] for r in items])
            angles = np.array([r["cos"] for r in items]).reshape(96, 2)
            alt = np.array([r["wrong"] for r in items])
            lengths = np.array([r["length"] for r in items]).reshape(96)
            check(
                all(np.isfinite(v).all() for v in (err, angles, alt, lengths)),
                "state controls",
            )
            valid = (
                (lengths > 0)
                & (np.abs(err) <= 1e-9)
                & (np.abs(angles).max(1) < 0.95)
                & (np.abs(alt[:, 0] - 1) <= 0.02)
            )
            result[name] = {
                "matched": int(valid.sum()),
                "max_rotation_error": float(abs(err).max()),
                "max_wrong_error": float(abs(alt[:, 0] - 1).max()),
                "max_rotation_cos": float(abs(angles).max()),
            }
            if i == 35:
                continue
            for role in ("k", "v"):
                key = name + "." + role
                vals = [r[key] for r in logs]
                norm = np.array([v["length"] for v in vals])
                ratios = np.array([v["ratio"] for v in vals])
                cos = np.array([v["cos"] for v in vals])
                check(
                    ratios.shape == cos.shape == (96, 3)
                    and all(np.isfinite(a).all() for a in (norm, ratios, cos)),
                    "projection controls",
                )
                errors = np.abs(ratios - 1).max(1)
                angles = np.abs(cos[:, :2]).max(1)
                valid = (norm > 0) & (errors <= 0.02) & (angles < 0.95)
                result[key] = {
                    "matched": int(valid.sum()),
                    "max_error": float(errors.max()),
                    "max_rotation_cos": float(angles.max()),
                }
    return result


def assess(rows, y, z):
    terms, markers, agreement = contrasts(z, y)
    second = {
        k.removeprefix("second."): v for k, v in z.items() if k.startswith("second.")
    }
    # Secondary slots have no rotated or late controls. Report behavior only.
    counts = limb_report.describe(z, y)
    other = {}
    for key in ("l", "u1", "pass.triple", "cut.triple"):
        other[key] = (
            strength(second[key], y[:, 2 + int(key in ("u1", "pass.triple"))])["choice"]
            > 0
        )
    ctrl = diagnostics(rows, y)
    tests = trio_stats.evaluate(terms)

    def passed(prefix):
        results = [v["pass"] for k, v in tests.items() if k.startswith(prefix + ".")]
        check(results, "missing contrast")
        return all(results)

    state = all(v["matched"] == 96 for k, v in ctrl.items() if k.count(".") == 1)
    proj = {
        role: all(v["matched"] == 96 for k, v in ctrl.items() if k.endswith("." + role))
        for role in ("k", "v")
    }
    joint = passed("site") and passed("joint")
    selective = joint and passed("control") and state
    verdict = {
        "site": passed("site"),
        "joint": joint,
        "controls": passed("control") and state,
        "coverage": passed("coverage"),
        "third": passed("third"),
        "route": selective and passed("third") and passed("coverage"),
        "v_over_k": passed("dominance"),
        "value_specific": passed("site")
        and passed("v")
        and proj["v"]
        and passed("dominance"),
        "key_controls": passed("k") and proj["k"],
        "pair_preserved": tests["preserve.pair"]["pass"],
        "triple_preserved": tests["preserve.triple"]["pass"],
        "three_v_over_k": passed("all_three"),
        "at_35_v_over_k": passed("last_read"),
    }
    return {
        "verdict": verdict,
        "tests": tests,
        "counts": counts,
        "diagnostics": ctrl,
        "first": markers,
        "agreement": agreement,
        "second": {
            "strict": int(np.logical_and.reduce(list(other.values())).sum()),
            "switched": int((other["l"] & other["u1"]).sum()),
        },
    }


def main(root):
    gate = data.main(root)
    check(
        gate["eligible"] and gate == preflight.read(p.ROOT / "trio-native.json"),
        "native gate",
    )
    native, _ = data.load(root, "base")
    raw, hashes = data.load(root, "edit")
    groups = {}
    for g in p.COHORTS:
        rows, y, z = data.group(raw, g)
        for r, base in zip(rows, data.group(native, g)[0], strict=True):
            data.replay(r, base)
        groups[g] = assess(rows, y, z)
    check(
        16 + sum(len(g["tests"]) for g in groups.values()) <= p.FAMILY,
        "combined test budget",
    )
    return {
        "hashes": hashes,
        "rules": lab_plan.digest(p.RULES),
        "native": lab_plan.digest(gate),
        "groups": groups,
        "verdict": {
            k: all(g["verdict"][k] for g in groups.values())
            for k in groups["237"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
