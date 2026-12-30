"""Recount scores without report helpers and keep the B-D contrast fixed under every cue."""

import json
from collections import Counter
from itertools import product
from math import comb

import pytest

from experiments.cale import pivot_arrow, pivot_deposit, pivot_inlet


def extract(sc, index, correct, recipient, alternate):
    row = sc["letters"][index]
    best, second = sc["values"][index]
    first = sc["top"][index][0] == ord(correct) - 33
    lead = row[ord(correct) - 65] - (second if first else best)
    assert (lead > 0) == (first and best > second)
    return lead, row[ord(recipient) - 65] - row[ord(alternate) - 65], row[1] - row[3]


def signs(counts, cue, arm, cell, family):
    n = counts[cue, "lost"] + counts[cue, "gained"]
    for tag, k in (("pos", "lost"), ("neg", "gained")):
        changed = counts[cue, k]
        prob = sum(comb(n, i) for i in range(changed, n + 1)) / 2**n
        assert cell["strict"][f"{cue}.{arm}.{tag}"] == {
            "for": changed,
            "against": n - changed,
            "p": prob,
            "pass": prob < 0.025 / family,
        }


@pytest.mark.parametrize(
    "name,num,plan,cap",
    [
        ("arrow", 407, pivot_arrow, 4096),
        ("inlet", 408, pivot_inlet, 8192),
        ("deposit", 409, pivot_deposit, 8192),
    ],
)
def test_subject_gap_and_fixed_letter_probe_from_raw_rows(name, num, plan, cap):
    d = json.loads((plan.ROOT / f"pivot-{name}.json").read_text())
    jobs = [
        json.loads((plan.ROOT / f"pivot-{num}/{name}-{j}.json").read_text())["rows"]
        for j in range(3)
    ]
    for key, cell in d["cells"].items():
        panel, verb, word, recipient = key.split(".")
        alternate = panel.replace(recipient, "")
        frame = 8 * plan.PANELS.index(panel) + 2 * list(
            product(("copy", "report"), ("Reply", "Answer"))
        ).index((verb, word))
        start = 96 * plan.PANELS.index(panel)
        pairs = plan.pairs()[start : start + 96]
        probes = Counter()
        for arm in plan.ARMS:
            totals = Counter()
            for i, pair in enumerate(pairs):
                index = 2 * (i // 3) + int(pair[0][-1] != recipient)
                for j, cue in enumerate(("first", "last")):
                    scores = jobs[i % 3][frame + j]["scores"]
                    args = (index, recipient if j else pair[0][0], recipient, alternate)
                    lead, gap, bd = extract(scores[arm], *args)
                    base, clean, _ = extract(scores["native.clean"], *args)
                    totals[cue, "wins"] += lead > 0
                    totals[cue, "lost"] += base > 0 >= lead
                    totals[cue, "gained"] += lead > 0 >= base
                    totals["cue"] += (1 if j else -1) * (clean - gap)
                    if j:
                        totals["loss"] += clean - gap
                        totals["lead"] += base - lead
                    if arm in ("B", "D"):
                        probes[cue] += (1 if arm == "B" else -1) * bd
            for cue in ("first", "last"):
                actual = d["frames"][key[:-1] + cue]["scores"][arm][recipient]["wins"]
                assert actual == totals[cue, "wins"]
                if arm != "native.clean":
                    signs(totals, cue, arm, cell, cap)
            for m in ("loss", "cue", "lead"):
                assert cell["means"][m][arm] == pytest.approx(
                    totals[m] / 96, abs=1e-12, rel=0
                )
        if num == 409:
            for m in ("loss", "cue"):
                means = cell["means"][m]
                corners = [0.0] + [means[str(i)] for i in range(1, 8)]
                # Check the six-order average using subset sizes, without permutations.
                for bit, label in ((1, "Q"), (2, "K"), (4, "V")):
                    contribution = sum(
                        (corners[j | bit] - corners[j]) / (3 * comb(2, j.bit_count()))
                        for j in range(8)
                        if not j & bit
                    )
                    assert cell["tests"][m + "." + label]["mean"] == pytest.approx(
                        contribution, abs=1.1e-9, rel=0
                    )
        else:
            for cue in ("first", "last"):
                assert cell["tests"][cue + ".response"]["mean"] == round(
                    probes[cue] / 96, 9
                )
