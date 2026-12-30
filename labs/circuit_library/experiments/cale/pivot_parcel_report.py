"""Recheck four filtered values, then test joint delivery with the final normalization gate."""

import hashlib
import json

from experiments.cale import pivot_parcel as p
from experiments.cale import pivot_stencil_report as s
from experiments.cale.causal_stats import check


def contrasts(y):
    out = {}
    for name in ("all", "gate"):
        out[name] = y[name]
        for sense in ("plus", "minus"):
            out[name + "." + sense] = y[name] - y[name + "." + sense]
    for tag in p.GROUPS:
        out.update(s.block_terms(y, tag, y["all"]))
    out["extra"] = y["tail.only"] - y["pair.only"]
    out["extra_drop"] = y["pair.omit"] - y["tail.omit"]
    a, b, z = y["combined"], y["other"], y[s.r.FULL]
    out.update(
        whole=z,
        move=a,
        drop=z - b,
        retain=a - 0.8 * z,
        upper=0.2 * z - b,
        lower=0.2 * z + b,
    )
    for arm, initial in (("tail_given_gate", "gate"), ("gate_given_tail", "tail.only")):
        out[arm] = a - y[initial]
        for sense in ("plus", "minus"):
            key = arm + "." + sense
            out[key] = a - y[key]
    for sign, label in ((1, "pos"), (-1, "neg")):
        out["eq_move_" + label] = 0.05 + sign * (a - z)
        out["eq_other_" + label] = 0.05 + sign * b
        out["joint_" + label] = sign * (a - y["tail.only"] - y["gate"])
    out.update({"split." + k: v for k, v in s.r.split_terms(y | {s.r.FULL: a}).items()})
    check(len(out) == 57, "413 family")
    return out


def decide(tests, controls, eligible):
    def ok(*names):
        return s.passed(tests, *names)

    def ready(name):
        return ok(name, name + ".plus", name + ".minus")

    value = eligible and controls["all"] and ready("all")
    gate = eligible and controls["gate"] and ready("gate")
    sites = {k: s.site(tests, k, value and controls[k]) for k in p.GROUPS}
    together = (
        gate
        and sites["tail"]["effect"]
        and ready("tail_given_gate")
        and ready("gate_given_tail")
        and ok("whole", "move", "drop")
    )
    verdict = {
        "all": value,
        "gate": gate,
        "extra": value
        and controls["pair"]
        and controls["tail"]
        and ok("extra", "extra_drop"),
        "combined": together,
        "retained": together and ok("retain", "upper", "lower"),
        "equivalent": together
        and ok("eq_move_pos", "eq_move_neg", "eq_other_pos", "eq_other_neg"),
    }

    def split(*keys):
        return ok(*("split." + k for k in keys))

    via = (
        together
        and controls["axis"]
        and controls["back"]
        and split(
            "whole",
            "axis",
            "back",
            "dominance",
            "front_plus",
            "front_minus",
            "back_plus",
            "back_minus",
        )
    )
    verdict["via"] = via
    verdict["axis_relative"] = via and split("retained", "bound_hi", "bound_lo")
    verdict["axis_equivalent"] = via and split(
        "eq_axis_pos", "eq_axis_neg", "eq_rest_pos", "eq_rest_neg"
    )
    for sign in ("pos", "neg"):
        verdict["joint_" + sign] = together and ok("joint_" + sign)
        verdict["axis_joint_" + sign] = via and split("interaction_" + sign)
    return verdict, sites


def shared(root):
    hashes = {}
    pairs = (
        ("native.clean", "native.clean"),
        ("native.swap", "native.swap"),
        ("gate", "0.w"),
        ("core", "0.z"),
    )
    for j in range(3):
        name = f"pivot-412/weave-{j}.json"
        raw = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        other = json.loads(raw)
        here = json.loads((root / f"pivot-413/parcel-{j}.json").read_bytes())

        def trunk(job):
            return {k: v for k, v in job.items() if k not in ("spec", "rows")}

        check(
            trunk(other) == trunk(here)
            and other["spec"] == p.shared.spec()
            and len(other["rows"]) == 24,
            "paired trunk",
        )
        for a, b in zip(here["rows"], other["rows"], strict=True):
            check(
                all(a["scores"][k] == b["scores"][v] for k, v in pairs), "paired scores"
            )
    return hashes


def main(root=p.ROOT):
    overlap = shared(root)
    return s.replay(root, p, "parcel", 413, 5424, contrasts, decide) | {
        "shared": overlap
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
