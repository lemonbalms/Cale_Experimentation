"""Verify native contributions and weight-edit contrasts from per-list records."""

import json
from pathlib import Path
from statistics import mean

from experiments.cale import dose_audit as dose
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

old = dose.old
CURRENT = ("originscan", "origincheck", "writeredit", "writercheck")
ENDINGS = ("find", "choose")
QUESTIONS = ("R1", "R4", "L1", "L4")


def history():
    seen = dose.history()
    for key in dose.CURRENT:
        group = {tuple(sorted(r["list"])) for r in old.experiment(key).rows()}
        check(len(group) == 48 and not seen & group, "previous cohort overlap")
        seen.update(group)
    check(len(seen) == 3408, "history")
    return seen


def verify_scan(path, rows, nominees, report):
    totals = {k: {e: [] for e in ENDINGS} for k in nominees}
    nheads = set()
    for i in range(3):
        parts = preflight.read(path / f"part-{i}.json")["layers"]
        nheads.add(sum(len(layer["norms"]) for layer in parts))
        local = [r for r in rows if r["block"] % 3 == i]
        for k, v in nominees.items():
            l, h = v["location"]
            for row, pair in zip(local[::8], parts[l]["pairs"], strict=True):
                end = ENDINGS[row["style"] // 2]
                if k == "head":
                    a = pair["heads"][0][h]
                else:
                    j = 2 if k == "attn" else 3
                    states = pair["states"]
                    a = sum(states[j][0]) - sum(states[j - 1][0])
                totals[k][end].append(a)
    check(nheads == {560}, "projection heads")
    for k, ends in totals.items():
        expected = (
            report["descriptive"][k]
            if "descriptive" in report
            else report["results"][k]["means"]
        )
        for x, y in zip(ends.values(), expected, strict=True):
            check(
                len(x) == 48 and abs(mean(x) - y[0]) < 1e-10, "candidate contribution"
            )


def read_projection(path, rows):
    ids = {
        r["id"]: (
            r["block"],
            r["style"] // 2,
            ("L" if r["left"] else "R") + str(r["k"]),
            r["suffix"],
        )
        for r in rows
    }
    x = {}
    for i in range(3):
        part = preflight.read(path / f"part-{i}.json")
        check(
            part["columns"] == 128 and part["shape"] == [2048, 4096],
            "writer dimensions",
        )
        for d in part["diagnostics"]:
            for j, key in enumerate(d["ids"]):
                x[ids[key]] = {k: v[j] for k, v in d["projection"].items()}
    check(len(x) == 768, "writer coverage")
    return x


def verify_scores(data, cells, tag):
    for e, end in enumerate(ENDINGS):
        rec = cells[end][tag]
        contrasts = {}
        for k, values in rec["mean"].items():
            for q, y in zip(QUESTIONS, values, strict=True):
                x = [data[b, e, q, 1][k] - data[b, e, q, 0][k] for b in range(48)]
                check(abs(mean(x) - y) < 1e-10, "particle contrast")
                contrasts[k, q] = x

        def loss(k, q="R1", contrasts=contrasts):
            return [
                a - b
                for a, b in zip(contrasts["base", q], contrasts[k, q], strict=True)
            ]

        tests = {"loss": rec["loss"], "specific": rec["specific"]}
        if tag == "score":
            tests.update(cells[end]["route"])
        for stage, t in tests.items():

            def series(k, stage=stage, loss=loss):
                if stage == "loss":
                    return loss(k)
                if stage == "specific":
                    rest = [loss(k, q) for q in QUESTIONS[1:]]
                    return [
                        value - mean(abs(x[b]) for x in rest)
                        for b, value in enumerate(loss(k))
                    ]
                if stage == "via":
                    return loss("via_" + k)
                return [x - y for x, y in zip(loss(k), loss("cut_" + k), strict=True)]

            target = series("erase")
            for name, control in (
                ("effect", None),
                ("net1", "ctrl1"),
                ("net2", "ctrl2"),
            ):
                other = series(control) if control else [0] * 48
                values = [x - abs(y) for x, y in zip(target, other, strict=True)]
                observed = t["tests"][name]
                check(abs(observed["ci"][1] - mean(values)) < 1e-10, "weight effect")
                panels = [mean(values[:24]), mean(values[24:])]
                check(
                    all(
                        abs(a - b) < 1e-10
                        for a, b in zip(panels, observed["panels"], strict=True)
                    ),
                    "weight panels",
                )
                check(
                    observed["passes"] == (min(*panels, observed["ci"][0]) > 0),
                    "weight decision",
                )


def decisions(rows, scores):
    """Count changes of single winners for R1, keeping ties as a fifth outcome."""
    group = [r for r in rows if not r["left"] and r["k"] == 1]
    check(len(group) == 192, "incorrect receiver count")
    base = [old.winner(scores["base"][r["id"]]) for r in group]
    result = {}
    for k in ("base", "erase", "ctrl1", "ctrl2", "via_erase", "cut_erase", "restore"):
        current = [old.winner(scores[k][r["id"]]) for r in group]
        hits = [
            (x == r["gold"], y == r["gold"])
            for r, x, y in zip(group, base, current, strict=True)
        ]
        result[k] = {
            "changed": sum(x != y for x, y in zip(base, current, strict=True)),
            "correct": sum(y for x, y in hits),
            "gained": hits.count((False, True)),
            "lost": hits.count((True, False)),
            "ties": current.count(-1),
        }
    check(result["base"] == result["restore"], "choice changes after restore")
    return result


def audit(root):
    seen = history()
    trials = {}
    vectors = 0
    for i, key in enumerate(CURRENT, 104):
        module = old.experiment(key)
        check(module.NAME == f"{key}-{i}", "index")
        path = root / module.NAME
        rows = module.rows()
        old.check_rows(rows, key)
        group = {tuple(sorted(r["list"])) for r in rows}
        check(len(group) == 48 and not group & seen, "list overlap")
        seen.update(group)
        report = old.experiment(key + "_report").report(path)
        check(report == preflight.read(path / "report.json"), "changed report")
        choices = {}
        if i == 104:
            nominees = report["nominees"]
        if i < 106:
            verify_scan(path, rows, nominees, report)
        else:
            check(
                old.experiment("writeredit").NOMINEE == nominees["head"],
                "different head",
            )
            raw = old.experiment("writeredit_report").raw(path, module, report["rules"])
            scores = raw[1]
            dose.grid.verify_positions(
                old.counts(rows, scores, key), report["positions"]
            )
            verify_scores(dose.reconstruct(rows, scores), report["cells"], "score")
            verify_scores(read_projection(path, rows), report["cells"], "projection")
            vectors += len(scores) * len(rows)
            choices = {"r1": decisions(rows, scores)}
        trials[module.NAME] = {
            **choices,
            "rows": len(rows),
            "arms": len(module.ARMS),
            "lists": lab_plan.digest(sorted(group)),
            "report": lab_plan.digest(report),
        }
    return {
        "disjoint_since_36": len(seen),
        "score_vectors": vectors,
        "nominees": nominees,
        "trials": trials,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
