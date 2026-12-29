from collections import Counter
from itertools import permutations

from experiments.cale import crossing_plan as p


def test_first_eligible_disjoint_panels_and_unchanged_matrices():
    assert len(p.history()) == 11664
    assert set(p.reference()) == {"27", "31", "35"}


def test_all_layouts_both_cues_and_unique_prompts_on_each_worker():
    orders = {"".join(a) for a in permutations("ABCD")}
    seen = set()
    for seed in p.SEEDS:
        panel = p.generate(seed)
        assert [sum(map(len, panel[i::3])) for i in range(3)] == [128] * 3
        for cue, cases in enumerate((panel[:24], panel[24:])):
            assert Counter(r[0]["letters"] for r in cases) == Counter(orders)
            positions = Counter()
            for rows in cases:
                assert len({(r["letters"], tuple(r["options"])) for r in rows}) == len(
                    rows
                )
                values = tuple(sorted(rows[0]["list"]))
                assert values not in seen
                seen.add(values)
                for r in rows:
                    assert (
                        r["cue"] == cue
                        and r["options"][r["slot"]] == r["list"][-1 if cue else 0]
                    )
                a, b, c, d = [rows[i] for i in p.matched(rows)]
                assert [r["prompt_gold"] for r in (a, b, c, d)] == [0, 1, 0, 1]
                for first, second in ((a, b), (c, d)):
                    assert first["letters"].translate(p.SWAP) == second["letters"]
                    assert first["options"] == second["options"]
                positions[a["letters"].index("B")] += 1
            assert positions == {1: 8, 2: 8, 3: 8}
    assert len(seen) == 192
