"""Matched channel contrasts and prespecified decisions on untouched prompts."""

import json

import numpy as np

from experiments.cale import pivot_cumin_report as prev
from experiments.cale import pivot_fennel_select as selection
from experiments.cale.causal_stats import check
from experiments.cale.pivot_mint_data import geometry
from experiments.cale.pivot_pine_data import check_scores

p, old = selection.p, prev.old
FIELDS = {
    "insert": ["insert"],
    "block": ["block"],
    "delete": ["ref", "erase"],
    "natural": ["ref"],
}


def inspect(row, first):
    check(
        set(row) == {"live", "start", "sizes"}
        and set(row["live"]) == set(p.MODES)
        and set(row["start"]) == set(p.EDGES)
        and set(row["sizes"]) == set(map(str, p.SIZES)),
        "coverage",
    )
    arrays = list(row["live"].values())
    for e, z in row["start"].items():
        check(set(z) == {"ref", e + ".plus", e + ".minus"}, "reference clamp")
        arrays.extend(z.values())
    for groups in row["sizes"].values():
        check(len(groups) == 3, "candidate and peers")
        for j, g in enumerate(groups):
            check(
                set(g) == {"ref", *p.EDGES}
                and all(set(g[k]) == {"insert", "block", "erase"} for k in p.EDGES),
                "measurements",
            )
            for part in [g["ref"], *(v for e in p.EDGES for v in g[e].values())]:
                check(
                    set(part) == {"scores", "grams"}
                    and len(part["scores"]) == (1 if j else 3),
                    "arm",
                )
                arrays.extend(part["scores"])
                a = selection.numbers(part["grams"], (2, 3, 3))
                if j:
                    check(
                        (a == a[:, :1, :1]).all() and (a >= 0).all(), "peer magnitude"
                    )
    check_scores(arrays, first)


def load(root):
    files, rank = selection.select(root)
    hashes = dict(rank["hashes"])
    name = "pivot-565/ranking.json"
    check(selection.read(root, name, hashes) == rank, "locked selection")
    measurements = []
    for j, rec in enumerate(files):
        x = selection.read(root, f"pivot-565/fennel-{j}.json", hashes)
        weights = {k: v for k, v in rec["weights"].items() if k != "source38"}
        check(
            x["job"] == j
            and x["weights"] == weights
            and x["groups"] == rank["groups"]
            and len(x["rows"]) == 16
            and x["ranking"] == hashes[name]
            and len(bytes.fromhex(x["columns"])) == 32,
            "held-out fingerprint",
        )
        for i, row in enumerate(x["rows"]):
            words = p.pairs()[i // 4 * 96 + j : i // 4 * 96 + 96 : 3]
            inspect(row, np.array([ord(w[0]) - 33 for pair in words for w in pair]))
        measurements.append(x["rows"])
    return files, rank, measurements, hashes


def get(row, keys):
    for k in keys:
        row = row[k]
    return row


def match(rows, e, n, key):
    path = () if key == "ref" else (e,)
    lengths = []
    for j in range(3):
        grams = np.array(
            [get(row, ("sizes", str(n), j, *path, key, "grams")) for row in rows]
        )
        if j == 0:
            result = geometry(grams)
        lengths.append(float(np.sqrt(grams[..., 0, 0].sum() / 192)))
    result["rms"] = lengths
    return result


def compare(y0, y1, insert, block, erase_start, erase_end):
    return {
        "insert": insert - y0,
        "block": y1 - block,
        "natural": y1 - erase_end,
        "delete": (y1 - y0) - (erase_end - erase_start),
    }


def collect(rows, earlier, ratios, i):
    letters = p.PANELS[i // 4][:2]
    words = p.pairs()[i // 4 * 96 : i // 4 * 96 + 96]

    def measure(*path):
        return prev.columns([get(row, path) for row in rows], words, letters, i % 2)

    live = {k: measure("live", k) for k in p.MODES}
    ref = live["ref"]
    baseline = old.eligibility({"lead": ref[:, :, 4]})
    geo = {k: geometry([a["geometry"][k] for a in earlier]) for k in p.EDGES}
    items, gates, diagnostics, stats = {}, {}, {}, {}

    def add(name, cols, ok, half=False):
        gates[name] = bool(ok)
        for j, c in enumerate(letters):
            for l, k in enumerate(p.METRICS):
                if not half or k in ("gap", "partner"):
                    items[f"{name}.{c}.{k}"] = np.stack([v[:, j, l] for v in cols], -1)

    for e, key in p.EDGES.items():
        base = baseline["eligible"] and geo[e]["matched"]
        modes = ("ref", e + ".plus", e + ".minus")
        start = {k: measure("start", e, k) for k in modes}
        add(e + "_total", [live[k] - live[key] for k in modes], base)
        add(e + "_value", [live[k] - start[k] for k in modes], base)
        a = start["ref"]
        stats[e] = {"base": prev.describe(a, ref, letters)}
        diagnostics[e] = {}
        for n in p.SIZES:
            size = str(n)
            checks = diagnostics[e][size] = {
                k: match(rows, e, n, k) for k in ("ref", "insert", "block", "erase")
            }
            peer_ok = all(0.95 <= r <= 1.05 for r in ratios[size])
            arms = []
            for j, b in ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0)):
                path = ("sizes", size, j)
                candidates = [
                    measure(*path, e, k, "scores", b)
                    for k in ("insert", "block", "erase")
                ]
                er = measure(*path, "ref", "scores", b)
                if not arms:
                    stats[e][size] = {
                        k: prev.describe(v, ref, letters)
                        for k, v in zip(
                            ("insert", "block", "eraseStart", "eraseEnd"),
                            [*candidates, er],
                            strict=True,
                        )
                    }
                arms.append(compare(a, ref, *candidates, er))
            for k, needed in FIELDS.items():
                ok = base and all(checks[f]["matched"] for f in needed)
                prefix = e + "_" + size + "_"
                x = [v[k] for v in arms]
                add(prefix + k, x[:3], ok)
                add(
                    prefix + "peer" + k.capitalize(),
                    [x[0], x[3], x[4]],
                    base and peer_ok,
                )
                if k in p.HALF:
                    add(
                        prefix + "half" + k.capitalize(),
                        [x[0] - 0.5 * (ref - a), x[1], x[2]],
                        ok,
                        True,
                    )
    return items, {
        "baseline": baseline,
        "geometry": geo,
        "gates": gates,
        "diagnostics": diagnostics,
        "live": {k: prev.describe(v, ref, letters) for k, v in live.items()},
        "stats": stats,
    }


def passing(votes, edge="U1", c="D"):
    qualifying = []
    for n in p.SIZES:
        parts = [
            "total",
            "value",
            *(
                f"{n}_{name}"
                for k in p.HALF
                for name in (k, "peer" + k.capitalize(), "half" + k.capitalize())
            ),
        ]
        if all(
            votes[f"{edge}_{part}.{c}.{metric}"]
            == direction * (1 if edge == "U1" else -1)
            for part in parts
            for metric, direction in (("gap", 1), ("partner", -1))
        ):
            qualifying.append(n)
    return qualifying


def main(root=p.ROOT):
    files, rank, jobs, hashes = load(root)
    check(p.FAMILY == old.p.FAMILY, "family")
    frames, trials, panels, words = {}, {}, {}, {}
    weights = old.draws(p.SEED)
    for j, group in enumerate(p.PANELS):
        for a, w in enumerate(("copy", "report")):
            for b, cue in enumerate(("first", "last")):
                i = j * 4 + 2 * a + b
                key = group + "." + cue + "." + w
                values, frame = collect(
                    [job[i] for job in jobs],
                    [f["rows"][i + 2] for f in files],
                    rank["ratios"],
                    i,
                )
                frames[key] = frame
                trials[key] = old.test_effects(values, frame["gates"], weights)
    for pair in ("AC", "BD"):
        for cue in ("first", "last"):
            key = pair + "." + cue
            for w in ("copy", "report"):
                panels[key + "." + w] = old.agree(
                    *(trials[f"{pair}{j}.{cue}.{w}"]["verdict"] for j in (1, 2))
                )
            words[key] = old.agree(panels[key + ".copy"], panels[key + ".report"])
    count = sum(6 * len(v["labels"]) for v in trials.values())
    check(count == p.TAILS <= p.FAMILY, "family coverage")
    return {
        "frames": frames,
        "trials": trials,
        "panels": panels,
        "words": words,
        "hashes": hashes,
        "rank": rank,
        "spec": rank["spec"],
        "tails": count,
        "passing": passing(words["BD.last"]),
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
