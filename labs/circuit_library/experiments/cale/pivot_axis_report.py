"""Audit calibration provenance and BF16 controls, then score all counterfactuals."""

import json
import re

import numpy as np

from experiments.cale import pivot_axis as p
from experiments.cale import pivot_foreign_report as prior
from experiments.cale import pivot_report as raw
from experiments.cale import trio_stats
from experiments.cale.causal_stats import check

ARMS = (*p.ARMS, "natural")
KEYS = {"top", "values", "letters"}
# Before unblinding, the dummy panel audit found 144 terms in each of two
# cohorts. Preserve the frozen plan and use a stricter simultaneous budget.
FAMILY = 512


def fit_check(a):
    check(len(a) == len(p.LAYERS), "fit count")
    for row in a:
        gram = np.asarray(row["cos"])
        means = np.asarray(row["means"])
        check(
            re.fullmatch(r"[a-f0-9]{64}", row["sha"])
            and means.shape == (4, 2)
            and np.isfinite(means).all()
            and (means[:, 0] > means[:, 1]).all()
            and gram.shape == (4, 4)
            and np.allclose(gram.T, gram)
            and np.allclose(gram.diagonal(), 1)
            and (np.linalg.eigvalsh(gram) > -1e-5).all()
            and 0 <= row["basis_error"] < 1e-5,
            "calibration basis",
        )


def validate(scores):
    check(
        set(scores) == KEYS and all(len(v) == 64 for v in scores.values()), "batch size"
    )
    for j in range(0, 64, 8):
        raw.row("BCDE", {k: v[j : j + 8] for k, v in scores.items()})


def read(root, *, study=p, key="axis", width=3):
    hashes = {}
    weights = prior.preflight_layers(root)
    fit = training = None
    rows = [None] * 192
    for j in range(3):
        data = raw.read(root / f"pivot-{study.GROUPS[0]}/{key}-{j}.json", hashes)
        check(data.pop("weights") == weights, "filter check")
        a = data.pop("fit")
        fit_check(a)
        natural = data.pop("natural")
        runs = data.pop("scores")
        check(
            len(natural) == 8 and len(runs) == 64 and data == study.metadata(j),
            "trial plan",
        )
        for batch in natural:
            validate(batch)
        if j:
            check(
                fit == a and training == natural[:4], "calibration differs by execution"
            )
        else:
            fit, training = a, natural[:4]
        for k, item in enumerate(runs):
            check(
                item["group"] == k % 32 // 8
                and [z[0] for z in item["reads"]] == list(p.LAYERS)
                and all(len(z) == width for z in item["reads"]),
                "contrast identity",
            )
            scores = item["scores"]
            validate(scores)
            for name, batch in scores.items():
                check(batch[:4] == batch[-4:], "changed restoration")
                i = 4 * (k % 16)
                batch.extend(natural[4 + k // 16][name][i : i + 4])
            rows[3 * k + j] = item
    return rows, hashes, weights, fit, training


def decode(pairs, records):
    n = len(pairs)
    shape = (n, -1, 2, 2)

    def get(key):
        a = np.asarray([r[key] for r in records])
        return a.reshape(*shape, a.shape[-1])

    top = get("top")[..., 0]
    v = get("values")
    letters = get("letters")
    inputs = np.asarray(
        [[[ord(w[0]) - 33, ord(w[-1]) - 33] for w in pair] for pair in pairs]
    )
    donor = inputs[:, ::-1, 1:2]
    x = {}
    for key, target in (("own", inputs), ("donor", donor)):
        ids = np.broadcast_to(target[:, None], top.shape)
        score = np.take_along_axis(letters, ids[..., None] - 32, axis=-1)[..., 0]
        x[key + "_gap"] = score - np.where(top == ids, v[..., 1], v[..., 0])
        x[key] = (x[key + "_gap"] > 0).astype(int)
        check(
            np.array_equal(x[key], (top == ids) & (v[..., 0] > v[..., 1])),
            "score mismatch",
        )
    return x


def native_gates(x, arms):
    out = {}
    for key in ("clean", "natural"):
        out[key] = [
            prior.order.pair.gate(
                {
                    "native": x["own"][:, arms.index(key), r],
                    "gap": x["own_gap"][:, arms.index(key), r],
                }
            )
            for r in (0, 1)
        ]
    return out


def geometry(rows):
    stats = np.asarray([[r[1] for r in t["reads"]] for t in rows])
    m = np.asarray([[r[2] for r in t["reads"]] for t in rows])
    check(
        stats.shape == (96, 6, 2, 2, 6)
        and m.shape == (96, 6, 8, 2, 2, 4)
        and np.isfinite(m).all()
        and np.isfinite(stats).all()
        and (m >= 0).all()
        and (stats[..., [1, 2, 4, 5]] >= 0).all()
        and np.array_equal(m[:, :, 0::2, :, :, 0], m[:, :, 1::2, :, :, 0])
        and (abs(stats[..., 3]) <= stats[..., 2] + 1e-5).all(),
        "audit dimensions",
    )
    a, b, leak, base = np.moveaxis(m, -1, 0)
    check((base > 0).all() and (leak <= b + 1e-5).all(), "reference length")
    tiny = a < 0.002 * base
    scale = np.where(tiny, base, a)
    err = abs(a - b) / scale
    overlap = leak / np.where(tiny, base, np.maximum(b, 1e-20))
    valid = np.where(
        tiny, (err <= 0.002) & (overlap <= 0.002), (err <= 0.03) & (overlap < 0.03)
    )
    out = {}
    for j, k in enumerate(p.TREAT):
        sl = (slice(None), slice(None), slice(2 * j, 2 * j + 2))
        out[k] = []
        for cue in range(2):
            idx = sl + (slice(None), cue)
            small = tiny[idx]
            out[k].append(
                {
                    "n": int(small.size),
                    "tiny": int(small.sum()),
                    "bad": int((~valid[idx]).sum()),
                    "max_relative": float(err[idx][~small].max(initial=0)),
                    "max_cos": float(overlap[idx][~small].max(initial=0)),
                    "max_tiny": float(
                        np.maximum(err[idx], overlap[idx])[small].max(initial=0)
                    ),
                }
            )
    check((stats[:, :, :, 1, 4] > 0).any(axis=1).all(), "empty restoration")
    return stats, out


def terms(x, stats, arms=ARMS):
    tests = {}
    for role in (0, 1):
        pos = stats[:, :, role, :, 0]
        for j, l in enumerate(p.LAYERS):
            c = pos[:, j, 1]
            name = f"probe{l}.{role}."
            tests[name + "hit"] = ((c > 0).astype(int), 0.5)
            tests[name + "signed.margin"] = (c, 0)
            tests[name + "select.margin"] = (c - pos[:, j, 0], 0)
        for metric, sfx in (("wins", ""), ("margin", "_gap")):
            for arm in ("full", "only", "minus", "erase", "preset", "refill"):
                remove = arm in ("minus", "refill")
                for key in ("own",) if arm in ("erase", "refill") else ("own", "donor"):
                    sign = (1 if key == "donor" else -1) * (-1 if remove else 1)
                    z = sign * x[key + sfx][:, :, role, 1]

                    def add(k, v, arm=arm, role=role, key=key, metric=metric):
                        tests[f"{arm}.{role}.{key}.{k}.{metric}"] = (v, 0)

                    y = z[:, arms.index(arm)]
                    bases = (
                        ("erase",)
                        if arm == "refill"
                        else ("full",)
                        if arm == "minus"
                        else ("natural", "clean")
                    )
                    for ref in bases:
                        add(ref, y - z[:, arms.index(ref)])
                    if arm in p.TREAT:
                        a, b = [
                            z[:, arms.index(arm + "." + k)] for k in ("rotate", "other")
                        ]
                        add("matched", y - np.maximum(a, b))
                    if key == "donor" and not remove:
                        first = x[key + sfx][:, :, role, 0]
                        add(
                            "cue",
                            y - z[:, 0] - (first[:, arms.index(arm)] - first[:, 0]),
                        )
    check(
        len(tests) == 144 and 2 * len(tests) <= FAMILY and FAMILY >= p.FAMILY,
        "test family",
    )
    return tests


def summarized(x, arms=ARMS):
    return {
        arm: {
            k: (
                v[:, i].mean(0).round(7) if k.endswith("gap") else v[:, i].sum(0)
            ).tolist()
            for k, v in x.items()
        }
        for i, arm in enumerate(arms)
    }


def joint(x, arms=ARMS, sites=("only", "preset")):
    result = {}
    for name in sites:
        data = []
        for r in (0, 1):
            ok = x["donor"][:, arms.index(name), r, 1].astype(bool)
            for ctrl in ("natural", "clean", name + ".rotate", name + ".other"):
                ok &= x["own"][:, arms.index(ctrl), r, 1].astype(bool)
            data.append(ok)
        result[name] = [np.flatnonzero(a).tolist() for a in [*data, data[0] & data[1]]]
    return result


def verdict(gates, audit, tests):
    gate = all(x["pass"] for g in gates.values() for x in g)
    out = {"native": gate}
    for arm in ("full", "only", "minus", "erase", "preset", "refill"):
        f = {k: v for k, v in tests.items() if k.startswith(arm + ".")}
        ok = gate and (arm not in audit or audit[arm][1]["bad"] == 0)
        out[arm] = ok and all(v["pass"] for k, v in f.items() if ".cue." not in k)
        if arm in ("full", "only", "preset"):
            out[arm + "_cue"] = (
                out[arm]
                and (arm not in audit or audit[arm][0]["bad"] == 0)
                and all(v["pass"] for k, v in f.items() if ".cue." in k)
            )
    out["transfer_depends"] = out["full"] and out["minus"]
    out["native_use"] = out["erase"] and out["refill"]
    for l in p.LAYERS:
        f = [
            v
            for k, v in tests.items()
            if k.startswith(f"probe{l}.") and ".select." not in k
        ]
        out[f"probe{l}"] = gate and all(v["pass"] for v in f)
        out[f"probe{l}_cue"] = out[f"probe{l}"] and all(
            v["pass"]
            for k, v in tests.items()
            if k.startswith(f"probe{l}.") and ".select." in k
        )
    return out


def grade(pairs, rows):
    stats, audit = geometry(rows)
    x = decode(pairs, [r["scores"] for r in rows])
    gate = native_gates(x, ARMS)
    tests = trio_stats.evaluate(terms(x, stats), family=FAMILY)
    coord = stats[..., 0]
    return {
        "gate": gate,
        "controls": audit,
        "tests": tests,
        "verdict": verdict(gate, audit, tests),
        "scores": summarized(x),
        "paired": joint(x),
        "probe": {
            "wins": (coord > 0).sum(0).tolist(),
            "ties": (coord == 0).sum(0).tolist(),
            "mean": coord.mean(0).tolist(),
            "by_pair": (coord > 0).reshape(4, 24, 6, 2, 2).sum(1).tolist(),
            "full_component": stats[..., 3].mean(0).tolist(),
            "full_norm": stats[..., 2].mean(0).tolist(),
        },
    }


def main(root=p.ROOT):
    rows, hashes, weights, fit, training = read(root)
    train, *groups = p.samples()
    base = decode(
        train,
        [
            {k: v[i : i + 4] for k, v in batch.items()}
            for batch in training
            for i in range(0, 64, 4)
        ],
    )
    cohorts = {
        name: grade(groups[i], rows[i * 96 : i * 96 + 96])
        for i, name in enumerate(p.GROUPS)
    }
    return {
        "plan": p.frozen()["plan"],
        "family": FAMILY,
        "hashes": hashes,
        "layers": weights,
        "fit": fit,
        "calibration": summarized(base, ("natural",)),
        "cohorts": cohorts,
        "replicated": {
            k: all(g["verdict"][k] for g in cohorts.values())
            for k in cohorts[p.GROUPS[0]]["verdict"]
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
