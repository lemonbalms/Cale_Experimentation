"""Separate motion before the gate, local transmission, and the score response."""

import json

import numpy as np

from experiments.cale import pivot_arrow_report as r
from experiments.cale import pivot_inlet as p
from experiments.cale.causal_stats import check


def validate(row, i):
    check(
        set(row) == {"scores", "probes", "turns", "decomposition", *p.SOURCES}
        and set(row["scores"]) == set(p.ARMS),
        "408 conditions",
    )
    shared = {k: row[k] for k in ("probes", "turns", "decomposition")}
    r.validate({**shared, "scores": {k: row["scores"][k] for k in p.prev.ARMS}}, i)
    for k in p.ARMS[len(p.prev.ARMS) :]:
        r.base.r.screen.validate(row["scores"][k])
    for name in p.SOURCES:
        v = row[name]
        check(set(v) == {"input", "turns", "change"}, "source")
        r.validate_gram(v["input"], (64,))
        g = r.validate_gram(v["turns"], (64, 2))
        x = r.base.r.numbers(v["change"], (64, 4))
        check(
            (x[:, 0] >= x[:, 1] ** 2 - 1e-10).all()
            and (x[:, 2:] >= 0).all()
            and (
                abs(np.sqrt(g[:, :, 0, 0]) - abs(x[:, 1:2])) <= x[:, 2:] + 1e-10
            ).all(),
            "mediator geometry",
        )


def diagnose(field):
    info = {}
    for name in p.SOURCES:
        d = field(name, "change")
        total = d[:, :, 0].sum()
        info[name] = {
            "input": r.turns(field(name, "input")),
            "turns": r.turns(field(name, "turns")),
            "signed": (-d[:, :, 1] * np.array([1, -1])).tolist(),
            "energy": float((d[:, :, 1] ** 2).sum() / total) if total > 0 else None,
            "length": np.sqrt(d[:, :, 0]).mean(0).tolist(),
        }
    return info


def intervention(y, name):
    return {(r.FULL if k == "move" else k): y[name + "." + k] for k in p.EDITS}


def contrasts(y, metric, other_panels):
    out = {}
    arms = [intervention(y, k) for k in p.SOURCES]
    for i, name in enumerate(p.SOURCES):
        v, other = arms[i], arms[1 - i]
        terms = r.split_terms(v)
        for tag in ("turn_plus", "turn_minus"):
            terms[tag] = v[r.FULL] - v[tag]
        if metric != "lead":
            terms["stronger"] = v[r.FULL] - other[r.FULL]
            terms["larger_axis"] = v["axis"] - other["axis"]
            for label, table in other_panels.items():
                terms[label] = v["axis"] - table[name + ".axis"]
        out.update({name + "." + k: x for k, x in terms.items()})
    z = y[r.FULL] - arms[0][r.FULL] - arms[1][r.FULL]
    return {**out, "interaction_pos": z, "interaction_neg": -z}


def source_gates(rows, group, frame, name):
    start = group * 8 + frame // 4 * 4
    frames = [rows[i][0] for i in range(start, start + 4)]

    def matched(key):
        return all(x[name][key]["group"]["matched"] for x in frames)

    return {
        "baseline": all(x["baseline"]["eligible"] for x in frames),
        "input": matched("input"),
        "axis": matched("turns"),
    }


def verdict(t, name, gates, other, others_match, target):
    def ok(keys, ms=("loss", "cue")):
        return r.passed(t, [m + "." + name + "." + k for m in ms for k in keys])

    need = ["whole", "turn_plus", "turn_minus"]
    routed = [
        "axis",
        "back",
        "dominance",
        "front_plus",
        "front_minus",
        "back_plus",
        "back_minus",
    ]
    delivery = gates["baseline"] and gates["input"] and ok(need)
    via = delivery and gates["axis"] and ok(routed)
    return {
        "delivery": delivery,
        "via": via,
        "lead": all(gates.values()) and ok(need + routed, ["lead"]),
        "relative": via and ok(["retained", "bound_hi", "bound_lo"]),
        "equivalent": via
        and ok(["eq_axis_pos", "eq_axis_neg", "eq_rest_pos", "eq_rest_neg"]),
        "dominant": via and all(other.values()) and ok(["stronger", "larger_axis"]),
        "specific": via and target and others_match and ok(["JE", "AC"]),
        "signed": target and gates["baseline"] and ok(["toward_pos", "excess_pos"]),
    }


def analyze(rows, group, frame, j):
    cell = r.analyze(rows, group, frame, j, plan=p)
    tests = {}

    def values(g, metric):
        return r.at([rows[8 * g + frame + i][1] for i in range(2)], metric, j)

    for m in ("loss", "cue", "lead"):
        others = (
            {k: values(g, m) for g, k in ((1, "JE"), (2, "AC"))} if group == 0 else {}
        )
        part = contrasts(values(group, m), m, others)
        if group == 0 and m != "lead":

            def scalar(name, metric=m):
                first, last = [
                    np.asarray(rows[frame + i][0][name]["signed"])[:, j] for i in (0, 1)
                ]
                return last - first if metric == "cue" else last

            for i, name in enumerate(p.SOURCES):
                a, b = scalar(name), scalar(p.SOURCES[1 - i])
                for tag, s in (("pos", 1), ("neg", -1)):
                    part[name + ".toward_" + tag] = s * a
                    part[name + ".excess_" + tag] = s * (a - b)
        tests.update({m + "." + k: v for k, v in part.items()})
    results = r.assess(tests, p.FAMILY)
    gates = [source_gates(rows, group, frame, k) for k in p.SOURCES]
    reasons = {}
    for i, name in enumerate(p.SOURCES):
        refs = all(all(source_gates(rows, g, frame, name).values()) for g in (1, 2))
        reasons[name] = {
            "gates": gates[i],
            "references": refs,
            "verdict": verdict(results, name, gates[i], gates[1 - i], refs, group == 0),
        }
    cell["sources"] = reasons
    cell["tests"].update({"path." + k: v for k, v in results.items()})
    return cell


def main(root=p.ROOT):
    return r.replay(root, p, "inlet", 408, validate, analyze, 7816, diagnose)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
