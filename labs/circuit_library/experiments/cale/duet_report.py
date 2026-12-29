"""Score rescue, joint closure, individual responses and logit interactions separately."""

import json

import numpy as np

from experiments.cale import duet_data as data
from experiments.cale import duet_plan as p
from experiments.cale import lab_plan, limb_report, preflight, spacing_data
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

CORNERS = {
    "closed": ("l", "pass.27", "pass.31", "pass.pair"),
    "open": ("cut.pair", "cut.31", "cut.27", "u1"),
}
CONTROLS = (*p.COMPARATORS, "35", "39", "rot0", "rot1", "wrong")


def evidence(z, y, *, counts_only=False):
    new = {k: strength(v, y[:, 1]) for k, v in z.items()}
    old = {k: strength(v, y[:, 0]) for k, v in z.items()}

    def w(k):
        return new[k]["choice"] > 0

    def o(k):
        return old[k]["choice"] > 0

    switch = o("l") & w("u1")
    pair = switch & w("pass.pair") & o("cut.pair")
    solo = w("pass.27") & w("pass.31")
    spared = w("cut.27") & w("cut.31")
    strict = pair & solo & spared
    markers = {
        "switched": switch,
        "bidirectional": pair,
        "either": switch & solo,
        "only_27": switch & w("pass.27") & ~w("pass.31"),
        "only_31": switch & ~w("pass.27") & w("pass.31"),
        "need_pair": switch & ~w("pass.27") & ~w("pass.31") & w("pass.pair"),
        "pair_fails": switch & ~w("pass.27") & ~w("pass.31") & ~w("pass.pair"),
        "bypass": switch & w("cut.pair"),
        "each_spared": switch & spared,
        "strict": strict,
    }
    if counts_only:
        return markers

    def gap(key):
        ix = np.arange(len(y))
        return z[key][ix, y[:, 1]] - z[key][ix, y[:, 0]]

    terms = {"incidence.above_tenth": strict.astype(float) - 0.10}
    for name, (off, a, b, both) in CORNERS.items():
        diff = gap(both) - gap(a) - gap(b) + gap(off)
        terms[f"interaction.{name}.positive"] = diff
        terms[f"interaction.{name}.negative"] = -diff
    for m in ("choice", "margin"):
        terms["site.l." + m] = old["l"][m]
        terms["site.u1." + m] = new["u1"][m]
        for direction, metric, base in (("pass", new, "l"), ("cut", old, "u1")):
            result = metric[direction + ".pair"][m]
            terms[f"joint.{direction}.{m}"] = result
            terms[f"joint.{direction}.{m}.effect"] = result - metric[base][m]
            for kind in CONTROLS:
                terms[f"control.{direction}.{kind}.{m}"] = (
                    result - metric[f"{direction}.{kind}"][m]
                )
        for k in ("27", "31"):
            terms[f"rescue.{k}.closed.{m}"] = new["pass." + k][m] - new["l"][m]
            other = "31" if k == "27" else "27"
            terms[f"rescue.{k}.open.{m}"] = new["cut." + other][m] - new["cut.pair"][m]
    return terms, markers


def summarize(markers, y):
    groups = {"all": np.ones(len(y), dtype=bool)}
    for pair in p.PAIRS:
        groups[pair] = (y[:, 0] == ord(pair[0]) - 65) & (y[:, 1] == ord(pair[1]) - 65)
        check(groups[pair].sum() == 16, "balance")
    tables = {}
    for label, mask in groups.items():
        entry = {k: int((v & mask).sum()) for k, v in markers.items()}
        check(
            sum(
                entry[k]
                for k in ("either", "only_27", "only_31", "need_pair", "pair_fails")
            )
            == entry["switched"],
            "partition",
        )
        tables[label] = {"n": int(mask.sum()), **entry}
    return tables


def directions(rows, y):
    log = [r["checks"] for r in rows]
    for r, ij in zip(log, y, strict=True):
        pair = "".join(chr(int(n) + 65) for n in ij[:2])
        check(r["wrong_pair"] == p.old.previous.WRONG[pair], "wrong target")
    result = {}
    for i in p.TARGET:
        for m in ("pass", "cut"):
            key = f"{m}.{i}"
            records = [r[key] for r in log]
            length, err, cos, wrong = [
                np.asarray([v[k] for v in records])
                for k in ("length", "error", "cos", "wrong")
            ]
            check(
                length.shape == (96, 1, 1)
                and cos.shape == (96, 2, 1, 1)
                and err.shape == (96,)
                and wrong.shape == (96, 2)
                and all(np.isfinite(t).all() for t in (length, err, cos, wrong)),
                "control shape",
            )
            ok = (
                (length[:, 0, 0] > 0)
                & (np.abs(err) <= 1e-9)
                & (np.abs(cos).max((1, 2, 3)) < 0.95)
                & (np.abs(wrong[:, 0] - 1) <= 0.02)
            )
            result[key] = {
                "matched": int(ok.sum()),
                "min_length": float(length.min()),
                "rot_error": float(np.abs(err).max()),
                "rot_cos": float(np.abs(cos).max()),
                "wrong_error": float(np.abs(wrong[:, 0] - 1).max()),
                "wrong_cos": float(np.abs(wrong[:, 1]).max()),
            }
    return result


def assess(rows, y, z):
    terms, markers = evidence(z, y)
    second = {k: z["second." + k] for k in p.SECOND}
    # Compute slot-two markers only. No tests on the repeated numbers.
    other = evidence(second, y[:, 2:], counts_only=True)
    tests = spacing_data.tests(terms)
    diagnostics = directions(rows, y)

    def ok(prefix):
        flags = [r["pass"] for k, r in tests.items() if k.startswith(prefix + ".")]
        check(flags, "undefined contrast")
        return all(flags)

    site = ok("site")
    paired = site and ok("joint")
    selective = (
        paired
        and ok("control")
        and all(r["matched"] == 96 for r in diagnostics.values())
    )
    verdict = {
        "site": site,
        "pair": paired,
        "selective": selective,
        "rescue": ok("rescue"),
        "incidence": ok("incidence"),
        "replacement": selective and ok("rescue") and ok("incidence"),
    }
    for key in CORNERS:
        for sign in ("negative", "positive"):
            name = f"interaction.{key}.{sign}"
            verdict[name] = tests[name]["pass"]
    return {
        "verdict": verdict,
        "tests": tests,
        "directions": diagnostics,
        "counts": limb_report.describe(z, y),
        "first": summarize(markers, y),
        "second": summarize(other, y),
    }


def main(root):
    gate = data.main(root)
    check(
        gate["eligible"] and gate == preflight.read(p.ROOT / "duet-native.json"),
        "native gate",
    )
    native, _ = data.load(root, "base")
    edited, hashes = data.load(root, "edit")
    groups = {}
    for g in p.COHORTS:
        rows, y, z = data.group(edited, g)
        for r, base in zip(rows, data.group(native, g)[0], strict=True):
            data.replay(r, base)
        groups[g] = assess(rows, y, z)
    return {
        "hashes": hashes,
        "native": lab_plan.digest(gate),
        "rules": lab_plan.digest(p.RULES),
        "groups": groups,
        "verdict": {
            k: all(v["verdict"][k] for v in groups.values())
            for k in groups["232"]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
