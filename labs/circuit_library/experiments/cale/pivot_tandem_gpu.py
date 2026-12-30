"""Measure the selected joint and complementary streams on the 415-416 trunk."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from experiments.cale import full, preflight
from experiments.cale import pivot_spine_gpu as w
from experiments.cale import pivot_tandem as p
from experiments.cale.causal_stats import check

s = w.s
original = w.early
late = w.late_native
EXTRA = tuple(k for k in p.ARMS if k not in p.prev.ARMS)


def append(x, arms, record):
    edits = {str(i): s.mix(x, i) for i in (1, 4, 5, 10)}
    check(s.peer(edits["5"]).equal(edits["10"]), "complement")
    turns = {p.FULL: record["turns"][p.FULL]}
    for k, before, after in (
        ("5", x, edits["5"]),
        ("back5", arms[p.FULL], edits["10"]),
    ):
        variants, turns[k] = s.rotate(before, after)
        edits.update({k + "." + tag: v for tag, v in variants.items()})
    check(tuple(edits) == EXTRA, "extra arms")
    return {**arms, **edits}, {**record, "joint": turns}


def run(dest, packed, source, folder, job):
    out = dest.parent / "pivot-417" / f"tandem-{job}.json"
    check(
        out.parent.is_dir()
        and not out.exists()
        and preflight.read(p.ROOT / "pivot-tandem-inputs.json") == p.spec(),
        "417 output",
    )
    records = []

    def early(layer, t, i, plan, build):
        def expand(x, ids, index):
            return append(x, *build(x, ids, index))

        original(layer, t, i, SimpleNamespace(ARMS=(*plan.ARMS, *EXTRA)), expand)

    def finish(layer, lm, head, t):
        late(layer, lm, head, t)
        scores = t["out"]["scores"]
        records.append(
            {"scores": {k: scores[k] for k in p.ARMS}, "turns": t["out"].pop("joint")}
        )
        for k in EXTRA:
            del scores[k]
        check(tuple(scores) == p.prev.ARMS, "preserve 415")

    with patch.object(w, "early", early), patch.object(w, "late_native", finish):
        w.run(dest, packed, source, folder, job)
    main = preflight.read(dest / f"filament-{job}.json")
    check(len(records) == 24 and main["spec"] == p.prev.spec(), "415 reference")
    main.update(spec=p.spec(), rows=records)
    full.atomic(out, json.dumps(main, separators=(",", ":"), allow_nan=False) + "\n")
    print("joint", job, flush=True)


if __name__ == "__main__":
    run(**vars(w.g.cli.cli().parse_args()))
