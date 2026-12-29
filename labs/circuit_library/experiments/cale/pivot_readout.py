"""Count all unforced first tokens, audit unedited rows, and run the frozen tests."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale import pivot_gate as g
from experiments.cale import pivot_path as p
from experiments.cale import pivot_report as r
from experiments.cale.causal_stats import check


def data(root):
    clean = p.native(root)
    hashes = {}
    shards = [r.read(root / "pivot-257" / f"path-{j}.json", hashes) for j in range(3)]
    meta = preflight.read(p.ROOT / "pivot-inputs.json")["meta"]
    for j, s in enumerate(shards):
        expected = g.metadata(j, meta)
        check(
            all(s[k] == v for k, v in expected.items())
            and s["study"] == lab_plan.digest(p.RULES),
            "path identity",
        )
        check(
            (s["layers"], s["undo"], s["hooks"]) == (40, 25, 4)
            and set(s["scores"]) == set(p.ARMS),
            "coverage",
        )
        check(
            all(
                s["scores"][t] == clean[j]["scores"]
                for t in ("clean", "reload", "undo")
            ),
            "recovery",
        )
    x = {t: g.reassemble(shards, t) for t in p.ARMS}
    return [{t: z[i] for t, z in x.items()} for i in range(2)], hashes


def drift(z, ref):
    # Six untouched rows per list. Include ties when computing differences in outcomes.
    rows = (0, 2, 3)
    return {
        k: {"changes": int(np.count_nonzero(v)), "abs_max": float(np.abs(v).max())}
        for k in ("gap", "native", "other", "tie")
        for v in [z[k][:, rows] - ref[k][:, rows]]
    }


def untouched(root):
    """Exploratory diagnostic. Count any rank or tie change on the six other rows."""
    out = {k: {} for k in g.p.GROUPS}
    for j in range(3):
        s = preflight.read(root / "pivot-257" / f"path-{j}.json")["scores"]
        for tag, records in s.items():
            if tag.startswith("code."):
                continue
            for i, row in enumerate(records):
                cell = out[g.p.GROUPS[i // 32]].setdefault(
                    tag, {"positions": 0, "top_changed": 0, "tie_changed": 0}
                )
                orig = s["clean"][i]
                for u in (0, 1, 4, 5, 6, 7):
                    cell["positions"] += 1
                    cell["top_changed"] += int(row["top"][u][0] != orig["top"][u][0])
                    a, b = row["values"][u]
                    c, d = orig["values"][u]
                    cell["tie_changed"] += int((a == b) != (c == d))
    return out


def score(x):
    results = trio_stats.evaluate(p.terms(x))
    matched = np.ones((96, 2), dtype=bool)
    chain = {}
    for tag, key in (
        ("clean", "native"),
        ("prefix", "other"),
        ("post", "other"),
        ("send", "other"),
        ("hold", "native"),
    ):
        matched &= x[tag][key][:, 1, :].astype(bool)
        chain[tag] = {
            "sides": matched.sum(0).tolist(),
            "both": int(matched.all(axis=1).sum()),
        }
    return {
        "descriptive_joint": chain,
        "verdict": p.verdict(results),
        "tests": results,
        "ko": {k: r.stats(v, 1) for k, v in x.items()},
        "drift": {
            k: drift(v, x["clean"]) for k, v in x.items() if not k.startswith("code.")
        },
    }


def main(root=p.ROOT):
    panels, hashes = data(root)
    results = {k: score(x) for k, x in zip(g.p.GROUPS, panels, strict=True)}
    return {
        "study": lab_plan.digest(p.RULES),
        "untouched": untouched(root),
        "hashes": hashes,
        "both": {
            k: all(r["verdict"][k] for r in results.values())
            for k in results["257"]["verdict"]
        },
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
