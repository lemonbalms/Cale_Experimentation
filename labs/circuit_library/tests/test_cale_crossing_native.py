"""Independent reconstruction of assignments and the balanced native controls."""

from itertools import permutations

import numpy as np

from experiments.cale import crossing_data as data
from experiments.cale import crossing_plan as plan
from experiments.cale import crossing_report as report


def winner(z):
    return z.index(max(z)) if z.count(max(z)) == 1 else -1


def test_original_cohorts_meet_both_gates():
    r = plan.preflight.read(plan.ROOT / "crossing-native.json")
    baseline, hashes = data.baseline(plan.ROOT)
    assert (
        r["eligible"]
        and data.lab_plan.digest(r) == report.GATE
        and hashes == r["hashes"]
    )
    for group, seeds in plan.GROUPS.items():
        records = r["groups"][group]
        all_rows = [
            (rows, answers)
            for seed in seeds
            for rows, answers in zip(plan.generate(seed), baseline[seed], strict=True)
        ]
        assert records["total"] == sum(len(seq) for seq, _ in all_rows) == 768
        total = 0
        for questions, answers in all_rows:
            for q, z in zip(questions, answers, strict=True):
                target = q["list"][-1 if q["cue"] else 0]
                letter = q["letters"][q["options"].index(target)]
                total += int(winner(z) == "ABCD".index(letter))
        assert total == records["all_correct"]
        for mode in ("matched", "original"):
            wins = []
            for rows, scores in all_rows:
                if mode == "matched":
                    ix = [
                        next(
                            i
                            for i, r in enumerate(rows)
                            if r["slot"] == slot and r["letters"][slot] == letter
                        )
                        for slot in (0, 1)
                        for letter in ("A", "B")
                    ]
                else:
                    ix = range(4)
                wins.append([winner(scores[i]) == rows[i]["prompt_gold"] for i in ix])
            v = np.array(wins)
            g = records[mode]
            assert v.sum(0).tolist() == g["counts"]
            assert [
                (v[:, a] & v[:, b]).sum() for a, b in [(0, 1), (2, 3), (0, 2), (1, 3)]
            ] == g["pairs"]
            assert g["pass"] and min(g["counts"]) >= 72 and min(g["pairs"]) >= 64
            assert all(min(t["panels"] + t["lower"]) > 0 for t in g["tests"].values())


def test_balanced_screen_handles_perfect_and_tied_interventions():
    panels = [r for s in plan.GROUPS["251"] for r in plan.generate(s)]
    data = []
    for rows in panels:
        clean = [[int(i == q["prompt_gold"]) for i in range(4)] for q in rows]
        example = {"clean": clean}
        for word in plan.MAPS:
            example[word + ".write.all"] = [
                [int(a == word[r["prompt_gold"]]) for a in "ABCD"] for r in rows
            ]
            example[word + ".sham1.all"] = clean
            example[word + ".sham2.all"] = [[0] * 4 for _ in rows]
        data.append(example)
    records = report.original(data, panels)
    assert records["write"]["both_orders"] == [96, 96]
    for key, value in records.items():
        assert set(value["directed"]) == {
            "".join(pair) for pair in permutations("ABCD", 2)
        }
        for pair in value["directed"].values():
            for row in pair:
                assert row["hit"] == int(key == "write") * 48
                assert row["retained"] == int(key in ("clean", "sham1")) * 48
