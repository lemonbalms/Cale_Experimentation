"""Bundle list pairs, raw first outputs and registered verdicts in one offline page."""

import json

from experiments.cale import pivot_foreign_report as f
from experiments.cale import pivot_order_report as order
from experiments.cale import pivot_permute_report as perm
from experiments.cale.causal_stats import check

ROOT = f.p.ROOT
p = order.p


def symbol(batch, n):
    if batch["values"][n][0] == batch["values"][n][1]:
        return "동점"
    i = batch["top"][n][0]
    return chr(i + 33) if 32 <= i < 58 else "기타"


def collect(root=ROOT):
    x = p.preflight.read(root / "pivot-order.json")
    dig, data = order.read(root)
    check(dig == x["hashes"] and x["plan"] == p.frozen()["plan"], "order digest")
    baseline = {}
    for g, words in zip(p.GROUPS, p.panels(), strict=True):
        original = x["cohorts"][g]
        out = {}
        for k, rows in data[g].items():
            vals = order.decode(words, rows)
            scores = order.pair.rr.summarize(vals)
            gate = order.pair.gate(vals["alpha" if k == "alphabetic" else "position"])
            check(
                original["scores"][k] == scores and original["gate"][k] == gate,
                "native gate",
            )
            out[k] = {
                "pass": gate["pass"],
                "answers": [[symbol(r, t) for r in rows] for t in range(2)],
            }
        baseline[g] = {"words": words, "results": out}
    y = p.preflight.read(root / "pivot-foreign.json")
    records, dig, layers = f.read(root)
    check(
        dig == y["hashes"]
        and y["plan"] == f.p.frozen()["plan"]
        and layers == y["layers"],
        "transfer digest",
    )
    cross = {}
    for j, (g, pairs) in enumerate(zip(f.p.GROUPS, f.p.panels(), strict=True)):
        block = y["cohorts"][g]
        out = {}
        for i, k in enumerate(f.p.FORMATS):
            start = 192 * j + 96 * i
            rows = records[start : start + 96]
            check(f.audit(rows) == block["audit"][k], "geometry")
            for role in (0, 1):
                d = f.decode(pairs, rows, role)
                check(
                    order.pair.rr.summarize(d) == block["scores"][k][role]
                    and f.paired(d) == block["paired"][k][role],
                    "transfer tally",
                )
                for arm in ("clean", "natural"):
                    check(
                        order.pair.gate(d[arm]) == block["gate"][k][role][arm],
                        "original gate",
                    )
            out[k] = [[symbol(z["scores"], a) for a in range(68)] for z in rows]
        check(
            block["verdict"]
            == f.verdict(block["gate"], block["audit"], block["tests"]),
            "branch verdict",
        )
        cross[g] = {"pairs": pairs, "result": out}
    check(
        y["replicated"]
        == {
            k: all(b["verdict"][k] for b in y["cohorts"].values())
            for k in y["cohorts"]["320"]["verdict"]
        },
        "replication",
    )
    return {
        "native": baseline,
        "cross": cross,
        "prompts": p.CONDITIONS,
        "arms": f.ARMS,
        "pass": y["replicated"],
    }


def permutations(root=ROOT):
    report = p.preflight.read(root / "pivot-permute.json")
    rows, dig, ref = perm.read(root)
    check(
        report["hashes"] == dig
        and report["layers"] == ref
        and report["plan"] == perm.p.frozen()["plan"],
        "permutation digest",
    )
    out = {}
    for j, (g, pairs) in enumerate(zip(perm.p.GROUPS, perm.p.panels(), strict=True)):
        result = {}
        block = report["cohorts"][g]
        for i, key in enumerate(perm.p.ORDERS):
            pos = j * 192 + i * 96
            trials = rows[pos : pos + 96]
            audit = f.audit(trials)
            for role in (0, 1):
                x = perm.decode(pairs, trials, role, key)
                check(
                    order.pair.rr.summarize(x) == block["scores"][key][role],
                    "order scores",
                )
                for t in (0, 1):
                    check(
                        dict(zip(perm.p.OPS, audit[role][t].values(), strict=True))
                        == block["audit"][key][role][t],
                        "dose",
                    )
                for a in ("natural", "clean", "alternative", "alternate-natural"):
                    check(
                        order.pair.gate(x[a]) == block["gate"][key][role][a],
                        "permutation gate",
                    )
            result[key] = [[symbol(z["scores"], n) for n in range(72)] for z in trials]
        check(
            block["verdict"]
            == perm.verdict(block["gate"], block["audit"], block["tests"]),
            "order verdict",
        )
        out[g] = {"pairs": pairs, "result": result}
    return {
        "data": out,
        "arms": perm.ARMS,
        "pass": {
            k: all(b["verdict"][k] for b in report["cohorts"].values())
            for k in report["replicated"]
        },
    }


def build(root=ROOT):
    body = json.dumps(
        collect(root) | {"perm": permutations(root)},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    check("<" not in body, "unsafe data")
    return (root / "pivot-order.html.in").read_text().replace("@@DATA@@", body)


if __name__ == "__main__":
    print(build(), end="")
