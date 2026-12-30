"""Test the signed and shared parts of natural final-row head output independently."""

import json
import re

import numpy as np

from experiments.cale import pivot_conduit_report as old
from experiments.cale import pivot_midpoint as p
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural")
D = ("mid_clean", "zero_delta")
M = ("mid_zero", "clean_delta")
PENALTY = ("zero_mid", "delta_clean")
MATCH = D + M + PENALTY


def read(root):
    rows, hashes, weights, fit, training = old.base.read(
        root, study=p, key="midpoint", width=2
    )
    prev = p.preflight.read(p.ROOT / "pivot-split.json")
    fingerprints = {}
    sentinel = old.base.raw.read(p.ROOT / "pivot-338/split-0.json", fingerprints)
    check(
        fingerprints.items() <= prev["split"]["hashes"].items()
        and weights == prev["weights"]
        and fit == prev["fit"]
        and training == sentinel["natural"][:4],
        "sentinel changed",
    )
    for row in rows:
        e = row["endpoints"]
        check(
            len(e) == 6
            and all(re.fullmatch(r"[a-f0-9]{64}", x) for x in e)
            and e[0] == e[-1],
            "unrestored projection",
        )
        check(
            set(row["projection"]) == set(row["precision"]) == set(p.BLOCKS),
            "head audit",
        )
    return rows, hashes, weights, fit


def geometry(rows):
    reads = np.array([[layer[1] for layer in row["reads"]] for row in rows])
    check(
        reads.shape == (96, 6, 16, 2, 2, 3)
        and np.isfinite(reads).all()
        and not reads[..., [0, 2]].any()
        and (reads[..., 1] > 0).all(),
        "non-native filter",
    )
    side = np.array([row["controls"] for row in rows])
    check(side.shape == (96, 2, 2, 2, 2, 5), "control dimensions")
    before, after = side[:, 0], side[:, 1]
    initial, final = old.prior.control(before), old.prior.control(after)
    actual = np.array([row["layout"] for row in rows])
    check(
        np.array_equal(actual, after[..., :2])
        and np.array_equal(before[..., [0, 3]], after[..., [0, 3]])
        and np.array_equal(before[initial], after[initial])
        and np.array_equal(before[~final], after[~final]),
        "control readback",
    )
    moved = np.array([row["turn_distance"] for row in rows])
    check(
        moved.shape == final.shape and np.isfinite(moved).all() and (moved >= 0).all(),
        "control motion",
    )
    good = final & (after[..., 0] > 0) & (after[..., 1] > 0) & (moved > 0)
    result = {
        "controls": {
            "before_bad": (~initial).sum((0, 1, 2)).tolist(),
            "bad": (~good).sum((0, 1, 2)).tolist(),
            "min_cos": after[..., 4].min((0, 1, 2)).tolist(),
        }
    }
    for key, heads in p.BLOCKS.items():
        prec = np.asarray([row["precision"][key] for row in rows])
        check(
            prec.shape == (96, 3)
            and prec.dtype.kind == "i"
            and (prec[:, 2] == 4 * 128 * len(heads)).all()
            and (prec >= 0).all()
            and (prec[:, :2] <= prec[:, 2:]).all(),
            "reassembly counts",
        )
        a = np.asarray([row["projection"][key] for row in rows])
        check(
            a.shape == (96, 2, 2, 8) and np.isfinite(a).all() and (a >= 0).all(),
            "projection audit",
        )
        if key == "pair":
            # Separate reductions of the same realized vector may differ by one fp32 step.
            x = actual[..., 0].astype(np.float32).view(np.int32)
            y = a[:, None, :, :, 1].astype(np.float32).view(np.int32)
            check(np.max(np.abs(x - y)) <= 1, "centre mismatch")
        denom = a[..., 1] + a[..., 2]
        ratio = a[..., 7] / np.maximum(denom, 1e-30)
        result[key] = {
            "missing": (a[..., :7] <= 0).any(-1).sum((0, 1)).tolist(),
            "reassembly": prec.sum(0).tolist(),
            "max_relative_error": ratio.max((0, 1)).tolist(),
            "mean_norm": a.mean((0, 1)).tolist(),
            "near_linear": bool((denom > 0).all() and (ratio < 0.05).all()),
        }
    return result


def terms(x):
    tests = {}
    for role in (0, 1):
        for key, lead, metric in (
            ("pair", "own_gap", "margin"),
            ("donor", "own", "wins"),
        ):

            def add(name, v, role=role, metric=metric):
                tests[f"{name}.{role}.{metric}"] = (v, 0)

            z = {k: x[key][:, i, role] for i, k in enumerate(ARMS)}
            own = {k: x[lead][:, i, role] for i, k in enumerate(ARMS)}
            values = {}
            for block in p.BLOCKS:
                zero, mid, delta, swap = [z[block + "." + mode] for mode in p.MODES]
                clean = z["clean"]
                a, b, c = [own[block + "." + mode] for mode in p.MODES[:3]]
                d = own["clean"]
                interaction = (mid - clean) - (zero - delta)
                values[block] = {
                    "mid_clean": mid - clean,
                    "zero_delta": zero - delta,
                    "swap_mid": swap - mid,
                    "mid_zero": mid - zero,
                    "clean_delta": clean - delta,
                    "zero_mid": a - b,
                    "delta_clean": c - d,
                    "zero_clean": a - d,
                    "zero_natural": a - own["natural"],
                    "interaction": interaction,
                    "opposite": -interaction,
                }
                for k, v in values[block].items():
                    add(block + "." + k, v[:, 1])
                    if block == "pair" and k in D + M:
                        add("cue." + k, v[:, 1] - v[:, 0])
            for block in ("pair", "h18"):
                for k in MATCH:
                    add(
                        block + ".over." + k,
                        (values[block][k] - values["other"][k])[:, 1],
                    )
            for k in ("turn", "reverse"):
                add(k, (z[k] - z["clean"])[:, 1])
    check(len(tests) == 204 and len(tests) * 2 <= p.FAMILY, "comparison count")
    return tests


def verdict(gate, geom, tests):
    native = all(v["pass"] for vs in gate.values() for v in vs)
    out = {"baseline": native}
    for metric in ("margin", "wins"):

        def passed(*names, metric=metric):
            return all(
                tests[f"{name}.{role}.{metric}"]["pass"]
                for name in names
                for role in (0, 1)
            )

        for b in ("pair", "h18"):
            ok = (
                native and not geom[b]["missing"][1] and not geom["other"]["missing"][1]
            )

            def within(keys, block=b):
                return passed(*(block + "." + k for k in keys))

            def adjusted(keys, block=b):
                return passed(*(block + ".over." + k for k in keys))

            signed = ok and within(D + ("swap_mid",)) and adjusted(D)
            if b == "pair":
                signed = (
                    signed
                    and not geom["controls"]["bad"][1]
                    and passed("turn", "reverse")
                )
            shared = ok and within(M) and adjusted(M)
            penalty = (
                ok
                and within(PENALTY + ("zero_clean", "zero_natural"))
                and adjusted(PENALTY)
            )
            for k, v in {
                "signed": signed,
                "shared": shared,
                "penalty": penalty,
                "joint": signed and shared and penalty,
                "interaction": ok and within(("interaction",)),
                "opposite": ok and within(("opposite",)),
            }.items():
                out[f"{b}.{k}.{metric}"] = bool(v)
        for k, names in (("signed", D), ("shared", M)):
            out[f"cue.{k}.{metric}"] = bool(
                out[f"pair.{k}.{metric}"]
                and not geom["pair"]["missing"][0]
                and passed(*("cue." + j for j in names))
            )
    return out


def grade(pairs, rows):
    x = old.outcome(pairs, rows)
    gate = old.base.native_gates(x, ARMS)
    geom = geometry(rows)
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    scores = old.base.summarized({k: v for k, v in x.items() if k != "pair"}, ARMS)
    for i, name in enumerate(ARMS):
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
        "verdict": verdict(gate, geom, tests),
    }


def main(root=p.ROOT):
    rows, hashes, weights, fit = read(root)
    cohorts = {
        tag: grade(pairs, rows[96 * i : 96 * (i + 1)])
        for i, (tag, pairs) in enumerate(zip(p.GROUPS, p.samples()[1:], strict=True))
    }
    repeated = {
        k: all(row["verdict"][k] for row in cohorts.values())
        for k in cohorts["344"]["verdict"]
    }
    return {
        "plan": p.frozen()["plan"],
        "family": p.FAMILY,
        "hashes": hashes,
        "weights": weights,
        "fit": fit,
        "cohorts": cohorts,
        "repeated": repeated,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
