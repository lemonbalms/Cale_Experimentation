"""Track identical examples across the three replacements at layers 35, 36 and 37."""

import hashlib
import json
from collections import Counter

import numpy as np

from experiments.cale import pivot_rooibos as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_hyssop_cases import interval, path
from experiments.cale.pivot_lovage_cases import compare, strict

# A label gives the layer whose complete native output was replaced.
ARMS = {
    "37": ("p7", "p23", "p14"),
    "36": ("u31", "putcarry23", "putcarry14"),
    "35": ("u1", "putinput23", "putinput14"),
}
TRACK = tuple(p.PAIRS)


def recovery(rows, draws, layer):
    dropped, primary, control = ARMS[layer]
    subset = [
        (j, b, n, {"d7": a[dropped], "14": a[primary], "23": a[control]})
        for j, b, n, a in rows
    ]
    report = compare(subset)
    t = report["transitions"]
    t["changed"] = t.pop("d7")
    loss = report["totals"]["losses"]
    gains = {k: t[k]["regained"] for k in ("14", "23")}
    ok = (
        loss >= 10
        and 2 * gains["14"] >= loss
        and gains["14"] > gains["23"]
        and t["14"]["new_loss"] == 0
    )
    data = np.zeros((draws.shape[1], 4))
    for j, x, _, a in subset:
        if strict(x) and not strict(a["d7"]):
            g, h = strict(a["14"]), strict(a["23"])
            data[j] += [1, g, h, g and h]
    check(data.sum(0)[:3].tolist() == [loss, gains["14"], gains["23"]], "loss keys")
    n, g, h, _ = (draws @ data).T
    rates = {
        "14": interval(g, n),
        "23": interval(h, n),
        "difference": interval(g - h, n),
    }
    return {
        **report,
        "gains": gains,
        "rates": rates,
        "overlap": int(data[:, 3].sum()),
        "pass": ok,
    }


def score(rows, draws):
    results = {k: recovery(rows, draws, k) for k in ARMS}
    patterns = Counter()
    data = np.zeros((draws.shape[1], 1 + len(TRACK)))
    for j, x, _, a in rows:
        if strict(x):
            lost = "+".join(k for k, (d, _, _) in ARMS.items() if not strict(a[d]))
            if lost:
                patterns[lost] += 1
        states = {"p0": x, **a}
        data[j] += [1, *[path(*(states[k] for k in p.PAIRS[name])) for name in TRACK]]
    for k, r in results.items():
        check(
            sum(n for tag, n in patterns.items() if k in tag) == r["totals"]["losses"],
            "same losses",
        )
    check((data[:, 0] == 8).all(), "whole stems")
    m = draws @ data
    gaps = {
        k: {"mean": float(data[:, i].mean() / 8), **interval(m[:, i], m[:, 0])}
        for i, k in enumerate(TRACK, 1)
    }
    return {"loss_sets": dict(patterns), "gap": gaps, "layers": results}


def main(root=p.ROOT):
    d = json.loads((root / "pivot-rooibos.json").read_bytes())
    groups = {k: [[] for _ in range(4)] for k in p.CONTEXTS}
    for j in range(3):
        name = f"pivot-621/trace-{j}.json"
        buf = (root / name).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == d["hashes"][name], "worker hash")
        for i, r in enumerate(json.loads(buf)["rows"]):
            block, c, _, _ = p.indices(i)
            for n, (base, count) in enumerate(
                zip(r["baseline"], r["second_count"], strict=True)
            ):
                arm = {k: v[n] for k, v in r["arms"]["axis"]["scores"].items()}
                groups[p.CONTEXTS[c]][block].append(
                    (3 * (n // 2) + j, base, count, arm)
                )
    rng = np.random.default_rng(p.SEED)
    w = [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(4)]
    out = {}
    for context, blocks in groups.items():
        paired = {}
        for panel, ids in (
            ("1", p.PANELS[0]),
            ("2", p.PANELS[1]),
            ("all", (1, 2, 3, 4)),
        ):
            rows = [
                (n + slot * 96, *row)
                for slot, block in enumerate(ids)
                for n, *row in blocks[block - 1]
            ]
            section = score(rows, np.concatenate([w[b - 1] for b in ids], axis=1))
            frames = [
                row
                for k, pair in d["frames"].items()
                if k.split(".")[1] == context and int(k[0]) in ids
                for row in pair.values()
            ]
            for key, g in section["gap"].items():
                check(
                    abs(
                        g["mean"]
                        - sum(r["means"][key][0] for r in frames) / len(frames)
                    )
                    < 1e-10,
                    "gap closure",
                )
            for layer, keys in ARMS.items():
                result = section["layers"][layer]
                for action, k in zip(("changed", "14", "23"), keys, strict=True):
                    check(
                        sum(sum(r["matrix"][k][b][0] for b in range(3)) for r in frames)
                        == result["transitions"][action]["wins"],
                        "all wins",
                    )
                if context == "change" and panel != "all":
                    base = d["transfer"][panel][keys[0]]
                    check(
                        sum(
                            base[letter][loss]
                            for letter in "BX"
                            for loss in ("lostN", "lostW")
                        )
                        == result["totals"]["losses"],
                        "both letter strata",
                    )
            paired[panel] = section
        paired["replicated"] = {
            k: all(paired[j]["layers"][k]["pass"] for j in "12") for k in ARMS
        }
        out[context] = paired
    return out


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, sort_keys=True, indent=2))
