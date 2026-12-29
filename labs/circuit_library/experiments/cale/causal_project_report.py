"""Predeclared held-out tests for transfer of a fixed selection direction."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_choice_changes as choices
from experiments.cale import causal_factor_report as f
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_heads_report as heads
from experiments.cale import causal_project as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check, correct

FROZEN = "0a04bae8cbdd3d55ce208e0c6c8afea875e0139697701e0135cf4cec09b9c50f"


def read(out, experiment, protocol, expected, columns):
    p.locked(out.parent)
    rows, scores = gate.read_trials(out, experiment, protocol)
    record = {
        "rules": protocol,
        "scores": lab_plan.digest(scores),
        "worst": 0.0,
        "zeros": 0,
        "roundoff": 0,
    }
    signals = {}
    for shard in p.weight.order.SHARDS:
        d = preflight.read(out / f"part-{shard}.json")["diagnostics"]
        ids = [x["id"] for x in rows if x["block"] % 3 == int(shard)]
        check([k for batch in d for k in batch["ids"]] == ids, "bad order")
        for batch in d:
            z = np.asarray(batch["projection"])
            check(z.shape == (8, columns) and np.isfinite(z).all(), "bad signal")
            signals.update(zip(batch["ids"], z, strict=True))
            check(
                set(batch["errors"]) == expected and len(batch["norm"]) == 3,
                "control missing",
            )
            for e in batch["errors"].values():
                check(len(e) == 8 and all(0 <= v < 0.03 for v in e), "control norm")
                record["worst"] = max(record["worst"], max(e))
            for v in batch["norm"].values():
                m = np.asarray(v)
                check(
                    m.shape == (8,) and np.isfinite(m).all() and (m >= 0).all(), "norm"
                )
                record["zeros"] += int((m == 0).sum())
            record["roundoff"] += int(np.sum(batch["roundoff"]))
    return rows, scores, signals, record


def describe(rows, scores, g):
    batch = [x for x in rows if x["lang"] == g]
    native = {}
    for layout in p.FORMS:
        m, c = heads.measures([x for x in batch if x["form"] == layout], scores, g)
        n = c["base"]["correct"]
        adv = float(-m["base"].mean())
        native[layout] = {
            "correct": n,
            "advantage": adv,
            "eligible": n > 24 and adv > 0,
        }
    m, c = heads.measures(batch, scores, g)
    hit = correct(batch, {x["id"]: scores["base"][x["id"]] for x in batch}).reshape(
        48, 4, 2
    )
    both = hit.all(2).repeat(2, axis=1)
    return (
        batch,
        m,
        both,
        {
            "native": native,
            "eligible": all(t["eligible"] for t in native.values()),
            "counts": c,
            "both_pairs": int(both.sum() // 2),
            "transitions": choices.analyze(batch, scores),
        },
    )


def contrasts(m, d, eligible, both):
    total = m["transfer"] - m["base"]
    send = m["send" + d] - m["base"]
    loss = m["transfer"] - m["rest" + d]
    controls = np.maximum(
        np.abs(m["plus" + d] - m["base"]), np.abs(m["minus" + d] - m["base"])
    )
    x = {"full": total, "send": send, "loss": loss, "over_random": send - controls}
    if d == "1":
        x["over_other"] = send - np.abs(m["other"] - m["base"])
    tested = {k: f.stats(t) for k, t in x.items()}
    ok = eligible and all(z["passes"] for z in tested.values())
    half = {k: f.stats(x[k] - 0.5 * total) for k in ("send", "loss")}
    return {
        "tests": tested,
        "passes": ok,
        "half": half,
        "majority": ok and all(z["passes"] for z in half.values()),
        "complement": f.stats(total - loss),
        "both": {
            k: float(v[both].mean()) if both.any() else None for k, v in x.items()
        },
    }


def report(out):
    expected = {k + str(d) for k in ("plus", "minus") for d in p.WIDTHS} | {"other"}
    rows, scores, signals, r = read(out, p, FROZEN, expected, 2)
    check(scores["restore"] == scores["transfer"], "restore mismatch")
    for g in ("ko", "en"):
        batch, m, both, v = describe(rows, scores, g)
        v["widths"] = {
            str(d): contrasts(m, str(d), v["eligible"], both) for d in p.WIDTHS
        }
        signs = []
        for a in batch:
            sign = np.array(
                [-1 if j == a["slot"] else 1 for j, t in enumerate(a["candidate"]) if t]
            )
            signs.extend(signals[a["id"]] * sign)
        v["aligned_per_pair"] = int((np.asarray(signs) > 0).sum() // 2)
        v["components"] = choices.decompose(batch, scores)
        r[g] = v
    for k in ("passes", "majority"):
        r[k] = [
            d for d in p.WIDTHS if all(r[g]["widths"][str(d)][k] for g in ("ko", "en"))
        ]
    return r


def main(name, fn):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(name)
    )
    print(json.dumps(fn(parser.parse_args().out), indent=2))


if __name__ == "__main__":
    main(p.NAME, report)
