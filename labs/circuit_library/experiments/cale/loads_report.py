"""Check independent held-out batch mechanisms without a model or live runtime."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, spacing_data
from experiments.cale import loads_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.drift_report import ALL, compare, winners


def validate(record, n):
    check(set(record) == {"loads", "scores", "different"}, "unexpected fields")
    counts, z, flags = record["loads"], record["scores"], record["different"]
    check(
        len(counts) == 40
        and all(
            type(v) is int and 0 <= v <= 2 * n * 7 * 8 and not v % 2 for v in counts
        ),
        "invalid counts",
    )
    check(
        len(flags) == len(z) == 2 and all(set(q) == set(p.MODES) for q in flags + z),
        "arms",
    )
    for i in range(2):
        native = flags[i]["native"]
        check(native[0] == 0 and native[1] == native[2], "reference")
        for mode in p.MODES:
            score = z[i][mode]
            check(len(score) == 4 and np.isfinite(score).all(), "score shape")
            a, b, both = flags[i][mode]
            check(both == flags[1 - i][mode][2], "opposite flag")
            check(
                (a | b) == (a | native[1]) == (b | native[1]), "inconsistent equality"
            )
            for mask, ref in zip(
                (a, b, both),
                (z[i]["native"], z[1 - i]["native"], z[1 - i][mode]),
                strict=True,
            ):
                check(type(mask) is int and 0 <= mask <= ALL, "mask")
                if not mask >> 39:
                    check(score == ref, "inconsistent final readout")
        check(not flags[i]["zero"][1] & 1, "first layer must match")


def read(seed, root):
    frozen = p.inputs()[str(seed)]
    rows = p.generate(seed)
    check(frozen == p.contract(seed, rows, frozen["inputs"]), "changed contract")
    data = [None] * 48
    files = []
    for j in range(3):
        obj = preflight.read(root / p.SEEDS[seed] / f"loads-{j}.json")
        blocks = list(range(j, 48, 3))
        check(
            {k: v for k, v in obj.items() if k != "results"}
            == {
                "seed": seed,
                "job": j,
                "blocks": blocks,
                "source": lab_plan.digest(frozen),
            },
            "source",
        )
        for block, rec in zip(blocks, obj["results"], strict=True):
            check(set(rec) == set(p.forms(seed)) and data[block] is None, "row")
            for key, item in rec.items():
                validate(item, 94 if key == "orig" else 95)
            data[block] = rec, rows[block * 16]["prompt_gold"]
        files.append(lab_plan.digest(obj))
    check(all(data), "incomplete")
    return data, files


def assess(rows, x):
    check(len(rows) == 96, "need two panels")
    y = np.asarray([k for _, k in rows])
    if x != "orig":
        check((y == 3).all(), "wrong label")
    records = [r[x] for r, _ in rows]
    z = {
        mode: np.asarray([[s[mode] for s in r["scores"]] for r in records])
        for mode in p.MODES
    }
    native = z["native"]
    pairs = {
        "peer": (native[:, 0], native[:, 1]),
        "zero_vs_original": (native, z["zero"]),
        "zero": (native[:, ::-1], z["zero"]),
        "all": (native[:, ::-1], z["all"]),
        "back": (native, z["back"]),
        "alone": (z["alone"][:, 0], z["alone"][:, 1]),
    }

    def diff(a, b):
        return {
            k: v
            for k, v in compare(a, b).items()
            if not k.startswith(("D_", "absolute_D_"))
        }

    scores = {key: diff(*pair) for key, pair in pairs.items()}
    masks = {
        name: np.asarray([[s[name][pos] for s in r["different"]] for r in records])
        for name, pos in (("zero", 1), ("all", 1), ("back", 0), ("alone", 2))
    }
    hidden = {
        key: {
            "all_matches": int((values == 0).sum()),
            "misses_by_layer": [int(((values >> i) & 1).sum()) for i in range(40)],
        }
        for key, values in masks.items()
    }
    outcomes = {}
    metrics = {}
    for arm, values in z.items():
        perf = spacing_data.strength(values, np.repeat(y[:, None], 2, axis=1))
        margins = perf["margin"]
        correct = margins > 0
        outcomes[arm] = {
            "correct": correct.sum(0).tolist(),
            "ties": (winners(values).sum(-1) > 1).sum(0).tolist(),
            "mean_margin": margins.mean(0).tolist(),
        }
        metrics[arm] = {"win": correct.astype(float), "margin": margins}
    accurate = min(outcomes["native"]["correct"]) >= 72

    def exact(key):
        return hidden[key]["all_matches"] == 192 and scores[key]["score_changes"] == 0

    verdict = {
        "native_movement": scores["peer"]["score_changes"] >= 90,
        "count_exchange": exact("all"),
        "count_restore": exact("back"),
        "isolation": exact("alone"),
        "first_output_alone": scores["zero"]["score_changes"] == 0,
        "intact_task": accurate if x != "3" else None,
    }
    verdict["primary"] = all(
        verdict[k]
        for k in ("native_movement", "count_exchange", "count_restore", "isolation")
    )
    return {
        "comparisons": scores,
        "hidden": hidden,
        "performance": outcomes,
        "verdict": verdict,
    }, metrics


def report(root=p.ROOT):
    check(len(p.history()) == 9552, "overlap")
    out = {}
    for group, seeds in p.COHORTS.items():
        (one, ha), (two, hb) = [read(seed, root) for seed in seeds]
        targets = {}
        stats = {}
        for x in p.forms(seeds[0]):
            targets[x], stats[x] = assess(one + two, x)
        out[group] = {"files": ha + hb, "targets": targets}
        if group == "217":
            tests = {}
            for arm in ("native", "alone"):
                for metric in ("margin", "win"):
                    loss = stats["0"][arm][metric] - stats["3"][arm][metric]
                    for i in range(2):
                        tests[f"{arm}.{i}.{metric}"] = loss[:, i]
            out[group]["loss"] = spacing_data.tests(tests)
    return {"protocol": lab_plan.digest(p.RULES), "studies": out}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
