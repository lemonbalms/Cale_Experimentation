"""Pre-specified stream recovery, protected readout and single-input contrasts."""

import json

import numpy as np

from experiments.cale import pivot_oak as p
from experiments.cale import pivot_oak_data as d
from experiments.cale import pivot_oak_intervals as ci
from experiments.cale.causal_stats import check
from experiments.cale.pivot_grove_report import Family, tally


def mean(z):
    return z.mean(axis=0).tolist()


def total(z):
    return z.sum(axis=0).tolist()


def gap(z):
    return z[..., 2] - z[..., 0]


def native(f):
    return f["data"][p.NATIVE]["native"]


def report_state(f, z, base):
    y = d.win(z)
    held = f["ok"] & (y == f["truth"])
    change = z[..., 2] - base[..., 2]
    return {
        "C": mean(z[..., 2]),
        "gap": mean(gap(z)),
        "lead": mean(d.margin(z, f["truth"])),
        "wins": total(y == f["truth"]),
        "rival": total(y == f["alt"]),
        "held": total(held),
        "ties": total(y < 0),
        "drift": mean(change),
        "mae": mean(abs(change)),
    }


def summarize(f, bank):
    return {
        k: report_state(f, z, bank["original"])
        for k, z in bank.items()
        if k != "restore"
    }


def preservation(pair):
    output = []
    ok = True
    for f in pair:
        items = summarize(f, native(f))
        counts = f["ok"].sum(0)
        for k in ("protected", *p.NULLS):
            ok = ok and bool(
                (np.asarray(items[k]["held"]) >= 0.95 * counts).all()
                and max(items[k]["mae"]) <= 0.5
            )
        output.append(items)
    return ok, output


def recover(f, k):
    bank = f["data"][k]
    risk = f["ok"] & (d.win(bank["drop"]["original"]) == f["alt"])

    def back(state, edit="original"):
        return risk & (d.win(bank[state][edit]) == f["truth"])

    masks = {q: back(q) for q in bank if q != "drop"}
    live = masks["live"]
    out = {
        "risk": total(risk),
        "original": {q: total(v) for q, v in masks.items()},
        "live_retained": {e: total(live & back("live", e)) for e in bank["live"]},
        "live_new": {e: total(~live & back("live", e)) for e in bank["live"]},
    }
    if k in p.SWAPS:
        both = masks["pair"]
        out.update(
            joint_only=total(both & ~masks["s0"] & ~masks["s3"]),
            also_live=total(both & live),
            also_direct=total(both & masks["direct"]),
            both=total(both & masks["other"]),
        )
    return out, masks, back


def response(f, k, state, e="original"):
    bank = f["data"][k]
    return gap(bank[state][e]) - gap(bank["drop"][e])


def effect(f, k, state, e="protected"):
    return response(f, k, state) - response(f, k, state, e)


def loss(f, k, state, e="protected"):
    b = f["data"][k][state]
    return b["original"][..., 2] - b[e][..., 2]


def contrasts(pair, k, j, valid, protected):
    last, first = pair
    s = Family()

    def test(name, v):
        return s.both(name, v[:, j], 0)

    def above(name, v, controls):
        results = [test(name, v)]
        for key, u in controls.items():
            results.append(test(name + "." + key, v - abs(u)))
        return all(results)

    _, masks, back = recover(last, k)
    stream = response(last, k, "pair")
    other = response(last, k, "other")
    saved = masks["pair"].astype(int) - masks["other"].astype(int)
    gains = above("pair", stream, {"first": response(first, k, "pair")})
    over = test("pair.other", stream - other)
    restored = test("rescue", saved)
    test("other", other)
    test("live", response(last, k, "live"))
    test("direct", response(last, k, "direct"))
    test("direct.pair", response(last, k, "direct") - stream)
    test("pair.s0", stream - response(last, k, "s0"))
    test("pair.s3", stream - response(last, k, "s3"))
    eligible = valid and all(q["input"][k]["group"]["matched"] for q in pair)
    verdict = {
        "stream_pair": eligible and gains and over,
        "recovery": eligible and restored,
    }
    origin = float(abs(loss(last, k, "drop")[:, j]).mean())
    gate = eligible and protected and origin <= 0.5
    for state in ("live", "direct", "pair", "other"):
        v = effect(last, k, state)
        controls = {"first": effect(first, k, state)}
        for side in p.NULLS:
            controls["decoder." + side] = effect(last, k, state, side)
            controls["input." + side] = effect(last, k + "." + side, state)
        passes = above("attenuate." + state, v, controls)
        verdict[state] = passes and gate
        test("half." + state, v - effect(last, k, state, "half"))
        test("reverse." + state, -effect(last, k, state, "amplify"))
    test("attenuate.diff", effect(last, k, "pair") - effect(last, k, "other"))
    raw = loss(last, k, "live")
    raw_checks = {"native": loss(last, p.NATIVE, "native")}
    removed = masks["live"] & ~back("live", "protected")
    action = [test("loss", removed.astype(int))]
    for side in p.NULLS:
        raw_checks["input." + side] = loss(last, k + "." + side, "live")
        raw_checks["decoder." + side] = loss(last, k, "live", side)
        null = masks["live"] & ~back("live", side)
        action.append(test("loss." + side, removed.astype(int) - null.astype(int)))
    declines = above("raw", raw, raw_checks)
    test(
        "raw.flip",
        (
            last["ok"] & (d.win(last["data"][k]["live"]["original"]) == last["truth"])
        ).astype(int)
        - (
            last["ok"] & (d.win(last["data"][k]["live"]["protected"]) == last["truth"])
        ).astype(int),
    )
    verdict["loss"] = verdict["live"] and all(action)
    verdict["raw"] = eligible and protected and declines
    return {
        "tests": s.tests,
        "eligible": eligible,
        "origin_mae": origin,
        "verdict": verdict,
    }


def frame(pair, matched):
    valid = all(f["eligibility"]["eligible"] for f in pair)
    protected, baseline = preservation(pair)
    last, first = pair
    info = {}
    for k in p.SOURCES:
        rows = []
        for f in (last, first):
            arms = f["data"][k]
            rows.append(
                {
                    "states": {s: summarize(f, b) for s, b in arms.items()},
                    "recovery": recover(f, k)[0],
                    "delta": {
                        q: {e: mean(response(f, k, q, e)) for e in b if e != "restore"}
                        for q, b in arms.items()
                        if q != "drop"
                    },
                    "product": mean(f["values"][k] - f["values"][p.NATIVE]),
                }
            )
        info[k] = rows
    return {
        "eligible": [f["eligibility"] for f in pair],
        "preserved": protected,
        "baseline": baseline,
        "inputs": [f["input"] for f in pair],
        "readings": info,
        "contrasts": {
            k: [contrasts(pair, k, j, valid, matched and protected) for j in (0, 1)]
            for k in p.SWAPS
        },
    }


def collect(trials, group, f):
    for k in p.SWAPS:
        _, masks, back = recover(f, k)
        for j, letter in enumerate(p.PANELS[p.GROUPS.index(group)]):
            bank = trials.setdefault(f"{group}.{letter}.{k}", {})
            quantities = {
                "stream_gap": response(f, k, "pair") - response(f, k, "other"),
                "extra_recoveries": masks["pair"].astype(int)
                - masks["other"].astype(int),
                "native_mae": abs(loss(f, p.NATIVE, "native")),
                "origin_mae": abs(loss(f, k, "drop")),
                "live_loss": loss(f, k, "live"),
                "attenuation": effect(f, k, "live"),
                "direct": effect(f, k, "direct"),
                "lost_recoveries": masks["live"] & ~back("live", "protected"),
            }
            for label, arr in quantities.items():
                bank.setdefault(label, []).append(arr[:, j])


def main(root=p.ROOT):
    jobs, meta = d.load(root)
    frames, trials = {}, {}
    for i in range(1, 24, 2):
        key = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        pair = [d.align(jobs, j) for j in (i, i - 1)]
        frames[key] = frame(pair, meta["geometry"]["matched"])
        collect(trials, p.GROUPS[i // 8], pair[0])
    count = tally(frames)
    check(len(frames) == 12 and count == 5088 <= p.FAMILY, "test family")
    return {**meta, "count": count, "frames": frames, "intervals": ci.intervals(trials)}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
