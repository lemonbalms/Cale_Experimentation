"""Independently recount the label-oriented effects and exact tails from raw scores."""

import json
from collections import Counter
from itertools import product
from math import comb

import pytest

from experiments.cale import pivot_chord, pivot_hinge, pivot_lattice


def score(row, k, token, target, other):
    a, b = row["values"][k]
    won = row["top"][k][0] == ord(token) - 33 and a > b
    letters = row["letters"][k]
    return letters[ord(target) - 65] - letters[ord(other) - 65], won


def check_signs(flags, cue, cell, scope, edit):
    # The positive tail measures losses of unique wins relative to native.
    n = flags[cue, "lost"] + flags[cue, "gained"]
    for tag, field in (("pos", "lost"), ("neg", "gained")):
        count = flags[cue, field]
        prob = sum(comb(n, k) for k in range(count, n + 1)) / 2**n
        result = cell["strict"][f"{cue}.{scope}.{edit}.{tag}"]
        assert result == {
            "for": count,
            "against": n - count,
            "p": prob,
            "pass": prob < 0.025 / 8192,
        }


@pytest.mark.parametrize(
    "num,name,plan",
    [
        (404, "hinge", pivot_hinge),
        (405, "chord", pivot_chord),
        (406, "lattice", pivot_lattice),
    ],
)
def test_report_matches_individual_letter_pairs_and_full_vocabulary_wins(
    num, name, plan
):
    report = json.loads((plan.ROOT / f"pivot-{name}.json").read_text())
    jobs = [
        json.loads((plan.ROOT / f"pivot-{num}/{name}-{i}.json").read_text())["rows"]
        for i in range(3)
    ]
    cases = list(product(("copy", "report"), ("Reply", "Answer")))
    for key, cell in report["cells"].items():
        panel, verb, word, target = key.split(".")
        other = panel.replace(target, "")
        group = plan.PANELS.index(panel)
        frame = 8 * group + 2 * cases.index((verb, word))
        pairs = plan.pairs()[96 * group : 96 * (group + 1)]
        for scope, edit in product(
            ("full", "last"), ("native", "remove", "plus", "minus", "all", "only")
        ):
            counts = Counter()
            for i, pair in enumerate(pairs):
                k = 2 * (i // 3) + int(pair[0][-1] != target)
                for j, cue in enumerate(("first", "last")):
                    table = jobs[i % 3][frame + j]["scores"]
                    args = (k, pair[0][0] if j == 0 else target, target, other)
                    margin, won = score(table[f"{scope}.{edit}.clean"], *args)
                    peer, _ = score(table[f"{scope}.{edit}.swap"], *args)
                    _, old = score(table[f"{scope}.native.clean"], *args)
                    counts[cue, "wins"] += won
                    counts[cue, "lost"] += old and not won
                    counts[cue, "gained"] += won and not old
                    counts["gap"] += (1 if j else -1) * margin
                    counts["cue"] += (1 if j else -1) * (margin - peer)
                    if j:
                        counts["loss"] += margin - peer
                        counts["diff"] += margin
            for metric in ("loss", "cue", "gap", "diff"):
                assert cell["means"][metric][scope][edit] == pytest.approx(
                    counts[metric] / 96, rel=0, abs=1e-12
                )
            for cue in ("first", "last"):
                frame_key = f"{panel}.{verb}.{word}.{cue}"
                raw = report["frames"][frame_key]["scores"][f"{scope}.{edit}.clean"]
                assert raw[target]["wins"] == counts[cue, "wins"]
                if edit != "native":
                    check_signs(counts, cue, cell, scope, edit)
