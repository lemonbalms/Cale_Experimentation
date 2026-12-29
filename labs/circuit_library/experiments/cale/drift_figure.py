"""Create a standalone viewer with verified per-list results and layer comparisons."""

import json
from pathlib import Path

from experiments.cale import drift_report as report
from experiments.cale import lab_plan, loads_report, preflight
from experiments.cale.causal_stats import check

p = report.p


def payload(root):
    summary = preflight.read(root / "drift-audit.json")
    check(summary["protocol"] == lab_plan.digest(p.RULES), "protocol")
    out = []
    for cohort, seeds in p.parent.p.COHORTS.items():
        hashes = []
        for seed in seeds:
            source = p.parent.p.generate(seed)
            records, new = report.panel(root, seed)
            hashes += new
            for i, (baseline, pair) in enumerate(records):
                row = source[i * p.parent.p.ROWS + p.parent.p.MAIN]
                check(
                    row["letters"][:2] == "BD" and row["prompt_gold"] == 3,
                    "wrong prompt",
                )
                record = {
                    "seed": seed,
                    "cohort": cohort,
                    "block": i,
                    "question": row["question"],
                    "labels": row["letters"],
                    "options": row["options"],
                }
                for x, item in pair.items():
                    record[x] = {k: item[k] for k in ("scores", "different", "loads")}
                    record[x]["stats"] = {
                        k: item["trace"][k]
                        for k in (
                            "gate",
                            "up",
                            "product",
                            "down",
                            "out",
                            "row.out",
                            "a.zero.out",
                            "b.zero.out",
                            "strict.out",
                        )
                    }
                    record[x]["solo"] = baseline["solo" + x][0]
                out.append(record)
        check(hashes == summary["studies"][cohort]["files"], "changed results")
    check(len(out) == 192, "cohorts")
    return {"216": out}


def heldout(root):
    summary = preflight.read(root / "loads-audit.json")
    spec = loads_report.p
    check(summary["protocol"] == lab_plan.digest(spec.RULES), "holdout protocol")
    data = {}
    for group, seeds in spec.COHORTS.items():
        files = []
        data[group] = []
        for seed in seeds:
            rows = spec.generate(seed)
            items, hashes = loads_report.read(seed, root)
            files += hashes
            for k, (tests, answer) in enumerate(items):
                row = rows[16 * k]
                record = {
                    "cohort": group,
                    "block": k,
                    "seed": seed,
                    "question": row["question"],
                    "labels": row["letters"],
                    "options": row["options"],
                    "answer": "ABCD"[answer],
                }
                for x, test in tests.items():
                    record[x] = {"loads": test["loads"]}
                    for key in ("scores", "different"):
                        record[x][key] = dict(zip(("a", "b"), test[key], strict=True))
                data[group].append(record)
        check(
            files == summary["studies"][group]["files"] and len(data[group]) == 96,
            "holdout records",
        )
    return data


def render(root=p.parent.p.ROOT):
    data = json.dumps(
        payload(root) | heldout(root),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("drift_view.html.in").read_text()
    check(template.count("__RECORDS__") == 1, "template")
    return template.replace("__RECORDS__", data)


if __name__ == "__main__":
    print(render(), end="")
