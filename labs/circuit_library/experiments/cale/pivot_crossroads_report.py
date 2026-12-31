"""Compare matched routes, native candidate margins and actual vocabulary choices."""

import json

import numpy as np

from experiments.cale import pivot_crossroads as p
from experiments.cale import pivot_neighbor_report as stats
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale.causal_stats import check

TOKENS = (
    "1607b4dc2d8627de7f97e1f1fbab3d263e2ada1fa778dc6ad4bf0c78827cbb45",
    "92cfc6b3b54622166ec23fe412a16df2dee2e8183db6cad885abd327ee3fa84c",
    "2459b4710ee567d98503c16f4c1b7847072acbb7737df7598cc7447ca36f1267",
)


def validate_scores(row, ids, word):
    check(verify.old.valid(row["nativeHash"]) and row["ids"] == ids.tolist(), "input")
    a = np.asarray(row["scores"])
    check(a.shape == (len(p.ARMS), 64, 11) and np.isfinite(a).all(), "scores")
    verify.scores(a[:, :, :9], ids, p.ARMS)
    r = np.asarray(row["rivals"])
    tie = np.asarray(row["rivalTies"])
    check(
        r.shape == (64, 2)
        and r.dtype.kind in "iu"
        and (r >= 0).all()
        and (r < 10**6).all()
        and (r != ids[:, :1]).all()
        and tie.shape == (64,)
        and tie.dtype.kind == "b",
        "rival IDs",
    )
    # Masking the target can change top-k tie-breaking. Compare scores in that case.
    n = a[0]
    target = ids[:, 0]
    win = n[:, 3] == target
    best = np.where(win, n[:, 6], n[:, 5])
    check((n[:, 9 + word] == best).all(), "best non-target")
    check(
        (
            tie | (r[:, word] == np.where(win, n[:, 4], n[:, 3])) | (n[:, 5] == n[:, 6])
        ).all(),
        "rival identity",
    )
    for k in (0, 1):
        idx = r[:, k]
        score = a[:, :, 9 + k]
        check(
            np.where(a[:, :, 3] == idx, score == a[:, :, 5], score <= a[:, :, 6]).all()
            and ((a[:, :, 4] != idx) | (score == a[:, :, 6])).all(),
            "rival rank",
        )
        for j in range(3):
            check(((idx != ids[:, j]) | (score == a[:, :, j])).all(), "repeated rival")
    check(((r[:, 0] != r[:, 1]) | (a[:, :, 9] == a[:, :, 10])).all(), "mutual rival")


def validate(root, j):
    raw = (root / f"pivot-713/chain-{j}.json").read_bytes()
    x = json.loads(raw)
    prior = (root / f"pivot-706/prefix-{j}.json").read_bytes()
    ref = json.loads(prior)
    doc = json.loads((root / "pivot-neighbor-0-direct.json").read_bytes())
    check(
        verify.old.sha(prior) == doc["sources"]["hashes"][f"prefix-{j}.json"]
        and x["job"] == j
        and x["tokens"] == TOKENS[j]
        and x["spec"]
        == p.spec()
        == json.loads((root / "pivot-crossroads-inputs.json").read_bytes())
        and all(
            x[k] == ref[k]
            for k in ("prior", "weights", "projection", "source", "factors")
        )
        and len(x["fold"]) == x["permutation_layers"] == x["undo_layers"] == 40
        and len(x["rows"]) == 32,
        "manifest",
    )
    for i, (calls, full, samples, fallback) in enumerate(x["fold"]):
        check(
            calls == 32 * p.CALLS.get(i, 3)
            and full == 1
            and samples == calls - 1
            and 0 <= fallback <= calls,
            "expert count",
        )
    for i, (row, (k, n)) in enumerate(zip(x["rows"], p.ROWS, strict=True)):
        validate_scores(row, verify.labels(p.Panel(k), n, j), (n // 2) % 2)
        check(row["rivals"] == x["rows"][i ^ 2]["rivals"], "rival pair")
    return x, verify.old.sha(raw)


def arrange(jobs):
    z = np.asarray([[r["scores"] for r in j["rows"]] for j in jobs])
    check(z.shape == (3, 32, len(p.ARMS), 64, 11), "shape")
    return (
        z.reshape(3, 2, 2, 2, 2, 2, len(p.ARMS), 32, 2, 11)
        .transpose(1, 6, 2, 7, 0, 3, 5, 8, 4, 9)
        .reshape(2, len(p.ARMS), 192, 2, 2, 2, 2, 11)
    )


def eligibility(y):
    n = y[0]
    m = n[..., 0] - np.where(n[..., 0] == n[..., 5], n[..., 6], n[..., 5])
    check(np.array_equal(m > 0, stats.wins(n)), "margin")
    q = m.reshape(2, 4, 24, 2, 2, 2, 2)
    wins = (q > 0).sum(2)
    ok = (wins.sum(1) >= 80) & (wins.min(1) >= 17) & (q.mean(2).min(1) > 0)
    return {
        "eligible": bool(ok.all()),
        "bad": np.argwhere(~ok).tolist(),
        "minWins": int(wins.sum(1).min()),
        "minQuarter": int(wins.min()),
        "minLead": float(q.mean(2).min()),
    }


def margin(y, metric):
    # Use the same rival ID on both sides of each directed comparison.
    if metric == "rival":
        score = y[..., 0] - np.stack([y[..., 0, 9], y[..., 1, 10]], -1)
        donor = y[0, ..., ::-1, 0] - np.stack([y[0, ..., 1, 9], y[0, ..., 0, 10]], -1)
    else:
        score = y[..., 0] - y[..., stats.METRICS[metric]]
        donor = score[0, ..., ::-1]
    return score, donor


def resample_counts(draws):
    # Each draw uses 96 stems in each of two blocks. Accumulating with
    # normalized weights introduces BLAS-dependent rounding at half-ULPs.
    counts = np.rint(draws * 192)
    check(
        np.array_equal(counts / 192, draws)
        and (counts >= 0).all()
        and (counts.reshape(-1, 2, 96).sum(-1) == 96).all(),
        "bootstrap counts",
    )
    return counts


def signals(y, metric, draws):
    counts = resample_counts(draws)
    scores, donor = margin(y, metric)
    home = scores[0]
    den = stats.count((donor - home) ** 2)
    values = {}
    e = {}
    for k, v in zip(p.ARMS, scores, strict=True):
        e[k] = den - stats.count((donor - v) ** 2)
        loss = stats.count(home - v)
        values[k] = {
            "mean": float(v.mean()),
            "meanByCue": v.mean((0, 1, 3, 4)).tolist(),
            "loss": float(loss.mean() / 16),
            "lossInterval": (
                np.quantile(counts @ loss, [0.025, 0.975]) / 3072
            ).tolist(),
            "lost": int(((home > 0) & (v <= 0)).sum()),
            "gained": int(((home <= 0) & (v > 0)).sum()),
            **stats.ratio(e[k], den, counts),
        }
    return values, e, scores


def contrasts(e):
    """Port the 710 serial gate to either start, then test localization and alternative paths."""
    l, a, b, c = e["source"], e["early"], e["early38"], e["earlyStop"]
    tests = dict(
        zip(
            p.prev.TESTS[:14],
            (
                l,
                2 * a - l,
                l - 2 * e["earlyOff"],
                a - e["earlyOff"],
                2 * e["source38"] - l,
                l - 2 * e["sourceStop"],
                2 * b - a,
                a - 2 * c,
                b - c,
                b - e["early37"],
                b - e["other38"],
                b - e["final38"],
                a - e["final"],
                2 * b - l,
            ),
            strict=True,
        )
    )
    groups = {"serial": p.prev.TESTS[:13], "half": p.prev.TESTS[:14]}

    def add(label, parts, base=()):
        keys = list(base)
        for name, v in parts.items():
            key = label + "." + name
            tests[key] = v
            keys.append(key)
        groups[label] = keys

    for k, alt in (("line", "rest"), ("rest", "line")):
        add(
            k,
            {
                "half": 2 * e[k] - a,
                "subset": e[k] - e[alt],
                "control": e[k] - e[k + "Ctrl"],
            },
        )
    for h in range(8):
        v = a - e[f"omit{h}"]
        add(f"h{h}", {"loss": v, "matched": v - (e["other"] - e[f"omit{h + 8}"])})
    for k, alt in (("all", "allOff"), ("allOff", "all")):
        add(
            k,
            {"over": 2 * e[k] - l, "under": l - 2 * e[alt], "more": e[k] - e[alt]},
            ("source",),
        )
    for k in p.WRITES:
        v = e[k]
        send, stop = e[k + "38"], e[k + "Stop"]
        add(
            k + "38",
            {
                "positive": v,
                "over": 2 * send - v,
                "under": v - 2 * stop,
                "more": send - stop,
            },
        )
        for part, alt in (("Att", "Mlp"), ("Mlp", "Att")):
            add(
                k + part,
                {"under": v - 2 * e[k + part], "stronger": e[k + alt] - e[k + part]},
                (k + "38.positive",),
            )
    return tests, groups


def inference(energy, scores, eligible):
    tests = {"specific": stats.sign(energy["late.source"] - energy["markers.source"])}
    gates = {"specific": ("specific",)}
    losses = {
        h: stats.count(scores[0] - scores[p.ARMS.index(f"weight{h}")]) for h in p.PARAM
    }
    tests["weight7"] = stats.sign(losses[7])
    for h in p.PARAM[1:]:
        tests[f"weight7-{h}"] = stats.sign(losses[7] - losses[h])
    gates["weight7"] = ("weight7", "weight7-6", "weight7-15")
    for s in p.SITES:
        raw, groups = contrasts({k: energy[s + "." + k] for k in p.LATE})
        tests.update({s + "." + k: stats.sign(v) for k, v in raw.items()})
        for label, keys in groups.items():
            gates[s + "." + label] = tuple(s + "." + k for k in keys)
    failed = {k: [t for t in keys if not tests[t]["pass"]] for k, keys in gates.items()}
    return {
        "tests": tests,
        "failed": failed,
        "passed": [k for k, f in failed.items() if not f and eligible],
    }


def decisions(y):
    flips = {}
    rows = {}
    for k, arm in zip(p.ARMS, y, strict=True):
        flips[k], v = stats.outcomes(y[0], arm)
        win = stats.wins(arm)
        prior = stats.wins(y[0])
        v.update(
            wonByCue=win.sum((0, 1, 3, 4)).tolist(),
            lostByCue=(prior & ~win).sum((0, 1, 3, 4)).tolist(),
            gainedByCue=(~prior & win).sum((0, 1, 3, 4)).tolist(),
            topGap=float((arm[..., 5] - arm[..., 6]).mean()),
        )
        rows[k] = v
    for s in p.SITES:

        def flip(k, s=s):
            return flips[s + "." + k]

        joint = flip("source")
        for key in p.LATE:
            v = rows[s + "." + key]
            v["shared"] = int((joint & flip(key)).sum())
            v["offEarly"] = int((joint & flip(key) & ~flip("early38")).sum())
        for a, b in [
            ("early", "earlyOff"),
            ("all", "allOff"),
            ("allOff", "all"),
            *((k + "38", k + "Stop") for k in p.SERIAL),
        ]:
            both = joint & flip(a) & ~flip(b)
            v = rows[s + "." + a]
            v["mediated"] = int(both.sum())
            v["blocks"] = stats.count(both).reshape(2, 96).sum(1).tolist()
            v["cues"] = both.sum((0, 1, 3)).tolist()
            if a.endswith("38"):
                v["retained"] = int((both & flip(a[:-2])).sum())
    return rows, flips


def duel(a, source):
    # Both rankings must actually transpose. Never use a top-k tie-break
    # or a different winning token to define the common wrong candidate.
    cells = a[
        [0, *[p.ARMS.index(source + "." + k) for k in ("source", "all", "allOff")]]
    ]
    if (cells[:2, ..., 5] == cells[:2, ..., 6]).any() or not np.array_equal(
        cells[0, :, 3], cells[1, ::-1, 3]
    ):
        return None
    wrong = int(stats.wins(cells[0, 0]))
    gaps = cells[..., 0] - cells[..., 9 + wrong]
    check((gaps[0] * gaps[1] < 0).all() and gaps[0, wrong] < 0, "exact exchange")
    return gaps.tolist()


def diagnostics(y, flips):
    cases = []
    for s in p.SITES:
        for stem, panel, cue, place in np.argwhere(flips[s + ".source"]).tolist():
            w = p.Panel(0).words(12 * (stem // 96) + 8 * panel)[stem % 96][place]
            a = y[:, stem, panel, cue, place]
            cases.append(
                {
                    "source": s,
                    "indices": [stem, panel, cue, place],
                    "letters": w,
                    "target": w[cue * 5],
                    "duel": duel(a, s),
                    "winners": a[..., 3].astype(int).tolist(),
                    "ties": (a[..., 5] == a[..., 6]).tolist(),
                    "wins": stats.wins(a).tolist(),
                    "near": (a[..., 0] - a[..., 1]).tolist(),
                    "far": (a[..., 0] - a[..., 2]).tolist(),
                }
            )
    return cases


def summarize(y, draws):
    info = eligibility(y)
    rows, flips = decisions(y)
    info.update(decisions=rows, cases=diagnostics(y, flips))
    for m in ("near", "far", "rival"):
        values, e, scores = signals(y, m, draws)
        info[m] = {"values": values}
        if m != "rival":
            info[m].update(inference(e, scores, info["eligible"]))
    return info


def run(root):
    jobs, hashes = zip(*(validate(root, j) for j in range(3)), strict=True)
    check(
        all(
            x["weights"] == jobs[0]["weights"] and x["factors"] == jobs[0]["factors"]
            for x in jobs
        ),
        "checkpoint",
    )
    draws = stats.old.draws(p)
    contexts = [summarize(y, draws) for y in arrange(jobs)]
    for j, ctx in enumerate(contexts):
        ctx["rivalTies"] = sum(
            sum(r["rivalTies"]) for x in jobs for r in x["rows"][16 * j : 16 * (j + 1)]
        )
    panels = [t[m] for t in contexts for m in ("near", "far")]
    count = sum(len(v["tests"]) for v in panels)
    check(count <= p.FAMILY == stats.p.FAMILY, "test family")
    passed = sorted(set.intersection(*(set(v["passed"]) for v in panels)))
    return {
        "sources": list(hashes),
        "tokens": TOKENS,
        "spec": p.spec(),
        "arms": p.ARMS,
        "contexts": contexts,
        "count": count,
        "passed": passed,
    }


if __name__ == "__main__":
    out = run(p.ROOT)
    stats.write(p.ROOT / "pivot-crossroads.json", out)
    print(out["count"], out["passed"])
    for c in out["contexts"]:
        print(
            c["eligible"],
            c["bad"],
            c["decisions"]["late.source"]["reverse"],
            c["decisions"]["markers.source"]["reverse"],
        )
