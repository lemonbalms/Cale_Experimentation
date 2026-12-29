"""Test directional signal exchange, selective suppression and reconstruction."""

import numpy as np

from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_mirror_report as mirror
from experiments.cale import causal_project_report as project
from experiments.cale import causal_recenter_report as rc
from experiments.cale import causal_seam as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "34a81df2a97db3ba1be9f31cfc2805d16e36dcedd68bc3d0e77b87bb0486891a"


def audit(out, rows, scores):
    p.project.locked(out.parent)
    signal = {k: {} for k in ("base", *p.SITES)}
    worst = 0.0
    for s in p.SITES:
        check(scores[s + "_restore"] == scores[s + "_send"], "score restoration failed")
    for i in p.weight.order.SHARDS:
        ds = preflight.read(out / f"part-{i}.json")["diagnostics"]
        batch = [r for r in rows if r["block"] % 3 == int(i)]
        check([k for d in ds for k in d["ids"]] == [r["id"] for r in batch], "order")
        for j, d in enumerate(ds):
            left = batch[j * 8]["left"]
            starts = [58, 58] + [57 if left else 58] * 2 + [59] * 4
            check(
                d["starts"] == starts and d["lasts"] == [v + 33 for v in starts],
                "alignment",
            )
            check(
                len(d["synthetic"]) == 4
                and all(
                    at == 23 and len(ids) == 5 and before == 92 and after == 93
                    for at, ids, before, after in d["synthetic"]
                ),
                "segmentation",
            )
            for k, recorded in signal.items():
                values = np.asarray(d[k if k == "base" else k + "_change"])
                check(
                    values.shape == (8, 4) and np.isfinite(values).all(), "projection"
                )
                recorded.update(zip(d["ids"], values, strict=True))
            for k in p.SITES:
                e = d[k + "_error"]
                check(len(e) == 8 and all(0 <= x < 0.03 for x in e), "control norm")
                worst = max(worst, max(e))
    return signal, worst


def winners(batch, scores):
    v = np.asarray([scores[r["id"]] for r in batch])
    unique = (v == v.max(1, keepdims=True)).sum(1) == 1
    return tuple(
        unique & (v.argmax(1) == [r[k] for r in batch]) for k in ("gold", "mirror")
    )


def transfer(gaps, signals, sign):
    shift = {k: sign * (v - gaps["base"]) for k, v in gaps.items()}
    report = {
        "tail": rc.stats(shift["tail"]),
        "margin": rc.stats(gaps["base"]),
        "base_signal": rc.stats(signals["base"]),
    }
    for s in p.SITES:
        send = shift[s + "_send"]
        vals = {
            "send": send,
            "net": send - abs(shift[s + "_control"]),
            "via": shift[s + "_via"],
            "loss": send - shift[s + "_hold"],
        }
        stats = {name: rc.stats(v) for name, v in vals.items()}
        local = stats["send"]["passes"] and stats["net"]["passes"]
        report[s] = {
            "stats": stats,
            "signal": rc.stats(sign * signals[s]),
            "localized": local,
            "mediated": all(v["passes"] for v in stats.values()),
        }
    report["extent"] = mirror.evidence(
        {s: shift["window_send"] - shift[s + "_send"] for s in ("space", "edge")}
    )
    return report


def analyze(rows, scores, signal, k, left):
    findings = {}
    for weak, strong in zip(p.CELLS[::2], p.CELLS[1::2], strict=True):
        gaps, wins, results = {}, {}, {}
        for m, sign in ((weak, 1), (strong, -1)):
            b = [
                r for r in rows if r["style"] == m and r["k"] == k and r["left"] == left
            ]
            check([r["block"] for r in b] == list(range(48)), "unpaired")
            wins[m] = {x: winners(b, v) for x, v in scores.items()}
            gaps[m] = {x: mirror.metric(b, v) for x, v in scores.items()}
            z = {x: mirror.metric(b, v) for x, v in signal.items()}
            t = transfer(gaps[m], z, sign)
            t["strict"] = {x: [int(v.sum()) for v in a] for x, a in wins[m].items()}
            results[m] = t
        behavior = mirror.evidence(
            {
                "margin": gaps[strong]["base"] - gaps[weak]["base"],
                "accuracy": wins[strong]["base"][0].astype(float)
                - wins[weak]["base"][0],
            }
        )
        switches = {}
        for arm in scores:
            f = wins[weak]["base"][1] & wins[weak][arm][0]
            r = wins[strong]["base"][0] & wins[strong][arm][1]
            switches[arm] = {
                "forward": int(f.sum()),
                "reverse": int(r.sum()),
                "both": np.flatnonzero(f & r).tolist(),
            }
        flags = {
            f: behavior["passes"] and all(t["window"][f] for t in results.values())
            for f in ("localized", "mediated")
        }
        findings[weak] = {
            **flags,
            "extent": flags["localized"]
            and all(t["extent"]["passes"] for t in results.values()),
            "behavior": behavior,
            "switches": switches,
            "results": results,
        }
    return findings


def report(out):
    rows, scores = gate.read_trials(out, p, FROZEN)
    signal, worst = audit(out, rows, scores)
    return {
        "rules": FROZEN,
        "scores": lab_plan.digest(scores),
        "worst": worst,
        **{
            f"{side}_{k}": analyze(rows, scores, signal, k, side == "left")
            for k in (1, 2)
            for side in ("right", "left")
        },
    }


if __name__ == "__main__":
    project.main(p.NAME, report)
