"""Audit batch composition and input-matched replay of routed expert outputs."""

import json
import math
from collections import Counter

from experiments.cale import lab_plan
from experiments.cale import pivot_company as p
from experiments.cale import pivot_rescue_report as rescue
from experiments.cale import pivot_screen_report as screen
from experiments.cale.causal_stats import check

FIELDS = (
    "incoming",
    "after_attention",
    "input",
    "ids",
    "weights",
    "routed",
    "mlp",
    "outgoing",
)


def validate_trace(trace, repair):
    check(
        set(trace) <= set(FIELDS) | ({"patches"} if repair else set()), "trace fields"
    )
    for name, record in trace.items():
        if name == "patches":
            check(
                record
                and record == sorted(set(record))
                and all(type(i) is int and 0 <= i < 40 for i in record)
                and "routed" in trace
                and record[0] >= trace["routed"][0],
                "patch layers",
            )
            continue
        layer, count, peak, pos = record
        check(
            all(type(i) is int for i in (layer, count, pos))
            and 0 <= layer < 40
            and count > 0
            and 0 <= pos < 64
            and math.isfinite(peak)
            and peak > 0,
            "trace difference",
        )
    check(
        trace.get("incoming", [40])[0] == min(40, trace.get("outgoing", [39])[0] + 1),
        "residual continuity",
    )


def single(batch, i):
    return {k: v[i] for k, v in batch.items()}


def outcome(row):
    first, second = row["values"]
    winner = row["top"][0]
    return {
        "winner": winner if first > second else None,
        "lead": row["letters"][0] - (second if winner == 32 else first),
    }


def audit(item, expected, original, natural):
    meta = item["meta"]
    check(meta == expected, "assignment")
    first = item["first"]
    check(len(first) == 4 and first[0] == {}, "reference")
    for i, t in enumerate(first):
        validate_trace(t, i == 3)
    ref, move, company, repair = item["scores"]
    for b in (ref, move):
        screen.validate(b)
    for row in (company, repair):
        check(set(row) == set(ref), "target scores")
        screen.raw.row("BCDE", {k: [v] * 8 for k, v in row.items()})
    slot = meta["slot"]
    a = single(ref, slot)
    b = single(move, (slot + 17) % 64)
    x = first[2]
    layer = x.get("routed", [40])[0]
    before = [x.get(k, [40])[0] for k in FIELDS[:5]]
    return {
        **meta,
        "replayed_batch": ref == original,
        "moved_rows_exact": sum(
            single(ref, j) == single(move, (j + 17) % 64) for j in range(64)
        ),
        "move_trace_equal": not first[1],
        "company_matches_challenge": company == single(natural, meta["challenge_slot"]),
        "company_matches_original": company == a,
        "first_routed_layer": layer if layer < min(before) else None,
        "first_routed_difference": x.get("routed"),
        "repair_first_matches": first[3].get("routed") == x.get("routed"),
        "patches": first[3].get("patches", []),
        "repair_path_equal": not set(first[3]).difference({"routed", "patches"}),
        "repair_scores_equal": repair == a,
        "arms": {
            k: outcome(row)
            for k, row in zip(p.PLAN["arms"], (a, b, company, repair), strict=True)
        },
    }


def counts(rows):
    def dist(items):
        return dict(sorted(Counter(str(v) for v in items).items()))

    return {
        "n": len(rows),
        "distinct_screen_batches": len({r["source_batch"] for r in rows}),
        "distinct_challenge_batches": len({r["challenge_batch"] for r in rows}),
        "moved_rows_exact": sum(r["moved_rows_exact"] for r in rows),
        **{
            key: sum(r[key] for r in rows)
            for key in (
                "replayed_batch",
                "move_trace_equal",
                "company_matches_challenge",
                "company_matches_original",
                "repair_first_matches",
                "repair_path_equal",
                "repair_scores_equal",
            )
        },
        "first_routed_layer": dist(r["first_routed_layer"] for r in rows),
        "patch_count": dist(len(r["patches"]) for r in rows),
        "correct": {
            a: sum(r["arms"][a]["lead"] > 0 for r in rows) for a in p.PLAN["arms"]
        },
        "changed_winner": {
            a: sum(
                r["arms"][a]["winner"] != r["arms"]["screen"]["winner"] for r in rows
            )
            for a in p.PLAN["arms"]
        },
    }


def main(root=p.ROOT):
    summary = p.prior.references(root)
    check(summary == screen.main(root), "screen evidence")
    _, natural, _, hashes = rescue.load(root, "challenge", summary)
    original = {}
    cases = []
    for job in range(3):
        part = screen.raw.read(root / f"pivot-366/screen-{job}.json", hashes)
        original.update(zip(part["batches"], part["scores"], strict=True))
    for job in range(3):
        run = screen.raw.read(root / f"pivot-372/company-{job}.json", hashes)
        check(
            run["job"] == job
            and run["plan"] == lab_plan.digest(p.PLAN)
            and run["summary"] == lab_plan.digest(summary),
            "replay protocol",
        )
        for (meta, _), item in zip(p.trials(summary, job), run["items"], strict=True):
            cases.append(
                audit(
                    item,
                    meta,
                    original[meta["source_batch"]],
                    natural[meta["challenge_batch"]],
                )
            )
    cases.sort(key=lambda x: (x["cohort"], x["case"]))
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "total": counts(cases),
        "cohorts": {
            label: counts([x for x in cases if x["cohort"] == label]) for label in "AB"
        },
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
