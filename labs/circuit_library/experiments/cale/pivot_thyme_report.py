"""Paired signed contrasts for wording signals, routed responses, and late readout."""

import json

import numpy as np

from experiments.cale import pivot_thyme as p
from experiments.cale import pivot_thyme_data as data
from experiments.cale.causal_stats import check
from experiments.cale.pivot_alder_factor import tail
from experiments.cale.pivot_peach_report import draws


def timeline(jobs, block):
    traces = [job["events"][block] for job in jobs]
    result = {}
    for edge in data.EDGES:
        result[edge] = {}
        for k in p.SIGNALS:
            z = data.combine([t[edge][k] for t in traces])
            energy = z[:, 0].sum()
            check(energy > 0, "nonzero contrast")
            parts = z[:, 1:].sum(0) / energy
            check(abs(parts.sum() - 1) < 1e-8, "additive shares")
            result[edge][k] = {
                "energy": float(energy),
                "shares": parts.tolist(),
                "positive": (z[:, 1:] > 0).sum(0).tolist(),
            }
    return result


def changes(row, align):
    def grid(keys, base):
        return np.stack(
            [row[key][:, : data.NUM] - row[base][:, : data.NUM] for key in keys], 1
        )

    movements = {}
    for name, src, dst in (("m0", "host", "write"), ("m1", "PT", "joint")):
        z = grid([dst, name + ".plus", name + ".minus"], src)
        movements.update(
            {name + "." + metric: z[:, :, i] for i, metric in enumerate(p.METRICS)}
        )
    if align:
        for mode in p.PATHS:
            for j, signal in enumerate(p.SIGNALS):
                z = np.stack([align[mode + "." + v][:, j, 0] for v in p.VARIANTS], 1)
                movements[f"{mode}.signal.{signal}"] = z
            for route in p.ROUTES:
                keys = [f"{mode}.{v}.{route}" for v in p.VARIANTS]
                origin = {"live": "host", "joint": "joint"}.get(route, "PT")
                z = grid(keys, origin)
                for i, metric in enumerate(p.METRICS):
                    movements[f"{mode}.{route}.{metric}"] = z[:, :, i]
        for name, (a, b) in p.CONTRASTS.items():
            for key in list(movements):
                if key.startswith(a + "."):
                    suffix = key[len(a) :]
                    movements[name + suffix] = movements[key] - movements[b + suffix]
    return sorted(movements), np.stack([movements[k] for k in sorted(movements)], 1)


def gate(baseline, geometry):
    ok = {k: g["matched"] and baseline["eligible"] for k, g in geometry.items()}
    if len(ok) > 2:
        for mode, sites in p.PATHS.items():
            ok[mode] = all(ok[mode + "." + s] for s in sites)
        for key, (a, b) in p.CONTRASTS.items():
            ok[key] = ok[a] and ok[b]
    return {k: v for k, v in ok.items() if "." not in k}


def tests(x, gates):
    controls = np.abs(x[:, :, 1:])
    result = []
    for sign in (1, -1):
        terms = sign * x[:, :, :1] - np.concatenate(
            (np.zeros_like(x[:, :, :1]), controls), 2
        )
        yes = (terms > 0).sum(0)
        no = (terms < 0).sum(0)
        weak = np.sign(terms).reshape(4, 24, -1, 3).sum(1).min(0)
        pv = np.array(
            [tail(int(a), int(b)) for a, b in zip(yes.flat, no.flat, strict=True)]
        ).reshape(yes.shape)
        valid = (
            (pv < 0.025 / p.FAMILY).all(1) & (weak > 0).all(1) & np.asarray(gates, bool)
        )
        result.append(
            {
                "yes": yes.tolist(),
                "no": no.tolist(),
                "weak": weak.astype(int).tolist(),
                "p": pv.tolist(),
                "pass": valid.tolist(),
            }
        )
    return result


def describe(y, host):
    ids, counts = np.unique(y[:, 10].astype(int), return_counts=True)
    return {
        "strict": int(y[:, 0].sum()),
        "margin": float(y[:, 1].mean()),
        "peer": int(y[:, 2].sum()),
        "gap": float(y[:, 3].mean()),
        "target": float(y[:, 4].mean()),
        "partner": float(y[:, 5].mean()),
        "rival": float(y[:, 6].mean()),
        "other": float(y[:, 7].mean()),
        "correct": int(y[:, 8].sum()),
        "ties": int(y[:, 9].sum()),
        "flips": int((y[:, 10] != host[:, 10]).sum()),
        "outside": float(y[:, 12].mean()),
        "markup": float(y[:, 13].mean()),
        "space": float(y[:, 14].mean()),
        "winners": {str(tok): int(n) for tok, n in zip(ids, counts, strict=True)},
    }


def case(row, align, gates, weights):
    names, x = changes(row, align)
    allowed = [gates[k.split(".")[0]] for k in names]
    trials = tests(x, allowed)
    w = weights @ x[:, :, 0] / 96
    ci = np.quantile(w, [0.025, 0.975], axis=0)
    return names, {
        "outcomes": {
            k: describe(y, row["host"])
            for k, y in row.items()
            if not {"plus", "minus"}.intersection(k.split("."))
        },
        "tests": trials,
        "mean": x.mean(0).tolist(),
        "intervals": ci.tolist(),
    }


def aggregate(frames, checks):
    out = {}
    for c in "ABCD":
        for cue, name in enumerate(("first", "last")):
            for h in range(4):
                i = int(c in "BD") * 16 + 2 * h + cue
                keys = checks[i]["effects"]
                outcomes = []
                for offset in (0, 8):
                    frame = frames[f"{i + offset}.{c}"]
                    votes = frame["tests"]
                    check(checks[i + offset]["effects"] == keys, "same tests")
                    outcomes.append(
                        np.array(votes[0]["pass"], int)
                        - np.array(votes[1]["pass"], int)
                    )
                both = np.where(outcomes[0] == outcomes[1], outcomes[0], 0)
                out[f"{c}.{name}.{h}"] = dict(zip(keys, both.tolist(), strict=True))
    paired = {}
    for c in "ABCD":
        for cue in ("first", "last"):
            key = c + "." + cue
            a, b = out[key + ".0"], out[key + ".3"]
            # Positive signal means movement toward the donor under either orientation.
            paired[key] = {
                k: v if (b[k] if ".signal." in k else -b[k]) == v else 0
                for k, v in a.items()
                if k.split(".")[0] in data.BRANCHES
            }
    return out, paired


def normalized(align):
    out = {}
    for name in p.PATHS:
        out[name] = {}
        for j, k in enumerate(p.SIGNALS):
            a = np.stack([align[name + "." + v][:, j] for v in p.VARIANTS], 1)
            denominator = a[:, 0, 1].sum()
            check(denominator > 0, "nonzero endpoint")
            out[name][k] = {
                "toward": (a[:, :, 0].sum(0) / denominator).tolist(),
                "distance": np.sqrt(
                    np.maximum(
                        0,
                        (a[:, :, 1] + a[:, :, 2] - 2 * a[:, :, 0]).sum(0) / denominator,
                    )
                ).tolist(),
            }
    return out


def main(root=p.ROOT, *, plan=p, key="thyme", number=545, tokens=data.TOKENS):
    jobs, meta = data.load(root, plan=plan, key=key, number=number, tokens=tokens)
    weights = draws(plan.SEED)
    traces = {}
    checks = {}
    frames = {}
    count = 0
    for i in range(32):
        group = p.PANELS[i // 8]
        baseline, geometry, sides, align = data.frame(jobs, i, plan=plan)
        gates = gate(baseline, geometry)
        checks[i] = {
            "baseline": baseline,
            "geometry": geometry,
            "gates": gates,
            "signals": normalized(align) if align else {},
        }
        if i % 8 < 2:
            traces[group + "." + p.FRAMES[i % 2][-1]] = timeline(
                jobs, i // 8 * 2 + i % 2
            )
        for c, row in zip(group[:2], sides, strict=True):
            names, result = case(row, align, gates, weights)
            frames[f"{i}.{c}"] = result
            checks[i]["effects"] = names
            count += 6 * len(names)
    check(
        len(frames) == 64 and len(traces) == 8 and count == p.TAILS <= p.FAMILY,
        "fixed family",
    )
    panels, paired = aggregate(frames, checks)
    return {
        **meta,
        "tails": count,
        "traces": traces,
        "checks": checks,
        "frames": frames,
        "panels": panels,
        "paired": paired,
    }


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":"), allow_nan=False))
