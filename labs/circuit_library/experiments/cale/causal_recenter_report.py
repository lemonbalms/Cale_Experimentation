"""Test whether a source-role shift persists, moves A-D logits and helps accuracy."""

from functools import lru_cache

import numpy as np

from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_offset_report as fit
from experiments.cale import causal_recenter as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "f87e5b46a3d21b9aa38dbaaf38ba72605d8f148365240d34cd0d855cc0b56e85"


@lru_cache(maxsize=1)
def resample():
    rng = np.random.default_rng(p.SEED)
    return np.concatenate(
        [rng.integers(i, i + 24, (10000, 24)) for i in (0, 24)], axis=1
    )


def stats(x, directional=False):
    v = np.asarray(x).reshape(48, -1).mean(1)
    check(np.isfinite(v).all(), "bad observations")
    lo, hi = np.quantile(v[resample()].mean(1), [0.025, 0.975])
    panels = v.reshape(2, 24).mean(1).tolist()
    record = {"ci": [float(lo), float(v.mean()), float(hi)], "panels": panels}
    tests = [float(lo), *panels]
    if x.shape == (48, 2, 2):
        record["ranks"] = x.mean((0, 1)).tolist()
        record["orders"] = x.mean((0, 2)).tolist()
        if directional:
            tests.extend([*record["ranks"], *record["orders"]])
    return record | {"passes": min(tests) > 0}


def read(out, rows):
    a = p.locked(out.parent)
    p.project.locked(out.parent)
    signals = {"base": {}, "adjust": {}}
    worst = 0
    for i in p.weight.order.SHARDS:
        batch = [r for r in rows if r["block"] % 3 == int(i)]
        parts = preflight.read(out / f"part-{i}.json")["diagnostics"]
        check(
            [j for b in parts for j in b["ids"]] == [r["id"] for r in batch],
            "wrong observations",
        )
        for n, b in enumerate(parts):
            dose = np.array([p.dose(r, a) for r in batch[8 * n : 8 * n + 8]])
            check(
                dose.shape == (8, 4) and np.array_equal(b["dose"], dose),
                "dose mismatch",
            )
            check(set(b["errors"]) == set(p.ARMS[-4:]), "missing control")
            for e in b["errors"].values():
                check(len(e) == 8 and min(e) >= 0 and max(e) < 0.03, "norm mismatch")
                worst = max(worst, max(e))
            for s, v in signals.items():
                v.update(zip(b["ids"], b[s], strict=True))
            actual = np.array(b["adjust"]) - np.array(b["base"])
            check(
                np.all(np.abs(actual - dose) < 0.03) and np.all(actual[dose == 0] == 0),
                "incorrect projection",
            )
    return signals, worst


def hits(batch, states, slot):
    y = np.asarray([states[r["id"]] for r in batch])
    truth = np.asarray([r[slot] for r in batch])
    win = y.argmax(1) == truth
    if slot == "slot":
        win &= (y == y.max(1, keepdims=True)).sum(1) == 1
    return win.astype(float).reshape(48, 2, 2)


def test_style(batch, signals, scores, cal):
    d = {k: fit.gap(batch, v) for k, v in signals.items()}
    letter = {k: fit.gap(batch, s) for k, s in scores.items()}
    base = fit.split(d["base"])
    shifted = fit.split(d["adjust"])
    orientation = -np.sign(np.repeat(cal, 24))[:, None, None]
    progress = {k: (z - letter["base"]) * orientation for k, z in letter.items()}
    random = np.max([np.abs(progress[k]) for k in p.ARMS[-4:]], axis=0)
    controls = progress["adjust"] - random
    before, after = (hits(batch, scores[k], "gold") for k in ("base", "adjust"))
    accuracy = after - before
    choice = np.array([1.0, -1.0])
    readout = {k: (z * choice > 0).astype(float) for k, z in d.items()}
    four = {k: hits(batch, s, "slot") for k, s in signals.items()}
    native = []
    for panel, mask in enumerate((slice(0, 24), slice(24, 48))):
        for order in (0, 1):
            c = int(before[mask, order].sum())
            u = float((letter["base"][mask, order] * choice).mean())
            native.append(
                {
                    "panel": panel,
                    "order": order,
                    "correct": c,
                    "margin": u,
                    "passes": c > 12 and u > 0,
                }
            )
    eligible = all(x["passes"] for x in native)
    results = {
        "raw": {k: stats(x) for k, x in base.items()},
        "corrected": {k: stats(x) for k, x in shifted.items()},
        "gap": stats(letter["base"]),
        "residual_gap": stats(letter["adjust"]),
        "offset_reduction": stats(abs(base["role"]) - abs(shifted["role"])),
        "readout": stats(readout["adjust"] - readout["base"]),
        "four": stats(four["adjust"] - four["base"]),
        "shift": stats(progress["adjust"], True),
        "net": stats(controls, True),
        "opposite": stats(-progress["opposite"], True),
        "target_shift": stats((letter["adjust"] - letter["base"]) * choice),
        "accuracy": stats(accuracy),
        "native": native,
        "eligible": eligible,
        "orders_by_rank": accuracy.reshape(2, 24, 2, 2).mean(1).tolist(),
        "counts": {
            k: t.sum((0, 1)).astype(int).tolist()
            for k, t in {
                "base": before,
                "adjust": after,
                "reverse": hits(batch, scores["opposite"], "gold"),
                "pair": readout["base"],
                "fixed_pair": readout["adjust"],
                "four": four["base"],
                "fixed_four": four["adjust"],
            }.items()
        },
    }
    results["centering"] = all(
        results[t]["passes"] for t in ("offset_reduction", "readout")
    )
    results["movement"] = all(
        results[t]["passes"] for t in ("shift", "net", "opposite")
    )
    results["improvement"] = (
        eligible
        and results["accuracy"]["passes"]
        and min(np.ravel(results["orders_by_rank"]).tolist()) >= 0
    )
    return results, base


def decide(ko, en, novel):
    tests = {
        "role": stats(-ko["role"]),
        "over_fixed": stats(-ko["role"] - abs(ko["fixed"])),
        "over_english": stats(en["role"] - ko["role"]),
        "rank": stats(ko["rank"]),
        "phrasing": stats(novel["role"] - ko["role"]),
    }
    return {
        "tests": tests,
        "primary": all(t["passes"] for k, t in tests.items() if k != "phrasing"),
        "phrasing": tests["phrasing"]["passes"],
    }


def report(out):
    rows, scores = gate.read_trials(out, p, FROZEN)
    check(scores["restore"] == scores["base"], "replay failed")
    signals, worst = read(out, rows)
    calibration = p.locked(out.parent)
    r = {"rules": FROZEN, "scores": lab_plan.digest(scores), "worst": worst}
    natural = {}
    for g in ("ko", "en"):
        r[g] = {}
        for name in p.fit.STYLES:
            batch = fit.cells(rows, g, name)
            r[g][name], natural[g, name] = test_style(
                batch, signals, scores, calibration[g][name]["role"]
            )
    r.update(
        decide(
            natural["ko", "original_right"],
            natural["en", "original_right"],
            natural["ko", "new_right"],
        )
    )
    return r


if __name__ == "__main__":
    fit.project.main(p.NAME, report)
