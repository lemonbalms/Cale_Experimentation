"""Audit real filter edits and grade removal, delay and paired specificity separately."""

import json
from functools import partial

import numpy as np

from experiments.cale import pivot_rank_report as rank
from experiments.cale import pivot_state_report as s
from experiments.cale import pivot_tap as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

base = s.base
OTHER = ("lag0", "lag2", "lag3")
CHANNELS = (*p.BACKGROUNDS, "difference")


def filters(weights):
    check([l for l, _ in weights] == list(p.LINEAR), "kernel coverage")
    ok = True
    for _, w in weights:
        seen = {w["base"]} | {w[e]["digest"] for e in p.EDITS[:-1]}
        check(
            w["restore"] == w["base"]
            and len(seen) == 8
            and all(map(rank.is_digest, seen)),
            "kernel identities",
        )
        for edit, column in zip(p.EDITS[:-1], (3, 2, 1, 0, 3, 1, 2), strict=True):
            x = w[edit]
            check(
                x["column"] == column
                and 0 < x["size"] < float("inf")
                and 0 < x["changed"] <= 4096
                and abs(x["cos"]) <= 1.000001,
                "bad filter",
            )
            if edit == "lag1":
                check(abs(x["cos"] - 1) < 1e-5, "wrong deletion")
            elif edit in p.MATCHED:
                ok &= (
                    abs(x["size"] / w["lag1"]["size"] - 1) <= 0.03
                    and abs(x["cos"]) < 0.03
                )
            else:
                check(x["cos"] == 0, "unrelated tap")
    return ok


def audit(raw, quality):
    geo, damage, local = s.extract(raw, 2)
    check(
        damage.shape == (96, 6, 8, 3, 2)
        and not damage[:, :, 7].any()
        and local.shape == (96, 6, 2, 2)
        and (local >= 0).all(),
        "filter damage",
    )
    out = []
    for t in (0, 1):
        z = damage[:, :, :7, :, t]
        counts = (z > 0).any(1).sum(0)
        response = local[:, :, :, t]
        out.append(
            {
                "source": s.source_ok(geo[:, t]),
                "pass": quality and bool((counts == 96).all() and (response > 0).all()),
                "affected": counts.tolist(),
                "mean_norm": z.mean((0, 1)).tolist(),
                "probe_range": s.span(response),
                "probe_layer_mean": response.mean(0).tolist(),
            }
        )
    return out


def terms(x):
    tests = {}
    for l, row in x.items():
        for t in (0, 1):
            for m, key in s.value.METRICS.items():

                def metric(tag, prefix="", m=m, key=key, row=row, t=t):
                    if tag == "difference":
                        return (
                            row[prefix + "pair"][key][:, t]
                            - row[prefix + "first"][key][:, t]
                        )
                    k = ("native" if m == "wins" else "gap") if tag == "clean" else key
                    return row[prefix + tag][k][:, t]

                unit = {
                    "anchor": (metric("post27"), 0.5 if m == "wins" else 0),
                    "second": (metric("difference"), 0),
                    "specific": (
                        metric("pair")
                        - np.maximum.reduce([metric(a) for a in p.rank.ctl.CONTROLS]),
                        0,
                    ),
                }
                for tag in CHANNELS:
                    loss = metric(tag, "lag1.")
                    unit[tag] = (metric(tag) - loss, 0)
                    for alt in OTHER:
                        unit[tag + "." + alt] = (metric(tag, alt + ".") - loss, 0)
                    unit[tag + ".matched"] = (
                        np.minimum.reduce([metric(tag, a + ".") for a in p.MATCHED])
                        - loss,
                        0,
                    )
                tests.update({f"{l}.{k}.{t}.{m}": v for k, v in unit.items()})
    check(len(tests) == 184, "filter contrasts")
    return tests


def verdict(gates, tests, checks):
    out = {}
    for l in "AB":
        for t in (0, 1):
            audit = checks[l][t]
            native = gates[l]["pass"]
            d = {
                "source": native
                and audit["source"]
                and s.passes(tests, l, t, "anchor", "second", "specific")
            }
            for tag in CHANNELS:
                allowed = audit["pass"] and (native if tag == "clean" else d["source"])
                d[tag + ".loss"] = allowed and s.passes(tests, l, t, tag)
                d[tag + ".over_lags"] = allowed and s.passes(
                    tests, l, t, *[tag + "." + k for k in OTHER]
                )
                d[tag + ".matched"] = allowed and s.passes(
                    tests, l, t, tag + ".matched"
                )
                d[tag] = all(d[tag + "." + k] for k in ("loss", "over_lags", "matched"))
            d["signal"] = d["pair"] and d["difference"]
            out.update({f"{l}.{k}.{t}": v for k, v in d.items()})
    return out


def grade(x, checks):
    gates = {l: base.gate(d["clean"]) for l, d in x.items()}
    tests = trio_stats.evaluate(terms(x), family=p.FAMILY)
    return {
        "gate": gates,
        "audit": checks,
        "tests": tests,
        "verdict": verdict(gates, tests, checks),
        "scores": {l: base.rr.summarize(d) for l, d in x.items()},
    }


def main(root=p.rank.p.ROOT):
    study = p.Study()
    weights = None
    for j in range(3):
        records = preflight.read(root / f"pivot-{p.GROUPS[0]}/tap-{j}.json")["audit"]
        w = records[0]["weights"]
        check(
            (weights is None or weights == w)
            and all("weights" not in r for r in records[1:]),
            "inconsistent filters",
        )
        weights = w
    quality = filters(weights)
    out = base.assemble(root, study, study.key, partial(audit, quality=quality), grade)
    out["weights"] = {"pass": quality, "layers": weights}
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
