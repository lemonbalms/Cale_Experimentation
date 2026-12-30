import json
from collections import Counter
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_duet_report as r


def test_ties_are_not_harms_and_sign_tails_are_one_sided():
    a = np.ones(96, dtype=bool)
    b = a.copy()
    assert r.sign(a, b)["p"] == 1
    b[:14] = False
    assert r.sign(a, b) == {"for": 14, "against": 0, "p": 2**-14, "pass": True}
    assert r.sign(b, a)["p"] == 1
    a[-1] = False
    assert r.sign(a, b)["p"] == (comb(15, 14) + 1) / 2**15


def test_j_and_k_and_swapped_order_have_the_same_assignment():
    jobs = []
    for j in range(3):
        result = []
        for batch in r.d.layout(j):
            rows = {}
            for arm in r.d.ARMS:
                rec = {"top": [], "values": [], "letters": []}
                for w in batch["words"]:
                    j_hit = w[-1] == "J" and arm == "cut"
                    values = [0] * 26
                    values[ord(w[-1]) - 65] = 1 if j_hit else 4
                    values[ord(w[0]) - 65] = 2
                    ids = sorted(range(26), key=lambda k: -values[k])[:2]
                    rec["top"].append([32 + x for x in ids])
                    rec["values"].append([values[x] for x in ids])
                    rec["letters"].append(values)
                rows[arm] = rec
            result.append(
                {"scores": rows, "distance": dict.fromkeys(r.d.ARMS, [0] * 64)}
            )
        jobs.append(result)
    for panel in range(2):
        last, _, m = r.score(jobs, panel, "last")
        first, _, _ = r.score(jobs, panel, "first")
        assert last["J"]["outcomes"]["cut"]["lost"] == 96
        assert last["K"]["outcomes"]["cut"]["lost"] == 0
        assert first["J"]["outcomes"]["cut"]["gained"] == 96
        assert m["diff"][:, 1, 0].min() == 3 and m["diff"][:, 1, 1].max() == 0


def test_recount_all_observed_leads_and_discordant_pairs():
    saved = json.loads((r.d.ROOT / "pivot-duet.json").read_text())
    assert r.main() == saved
    n = Counter()
    for job in range(3):
        source = json.loads((r.d.ROOT / f"pivot-383/duet-{job}.json").read_text())
        for b, row in zip(r.d.layout(job), source["rows"], strict=True):
            f = b["frame"]
            for i, w in enumerate(b["words"]):
                requested = w[0] if f == "first" else w[-1]
                for arm, x in row["scores"].items():
                    key = (b["panel"], f, w[-1], arm)
                    v, u = x["values"][i]
                    idx = ord(requested) - 65
                    gap = x["letters"][i][idx] - (
                        u if x["top"][i][0] == 32 + idx else v
                    )
                    n[key, "wins"] += int(gap > 0)
                    n[key, "sum"] += gap
    for label, group in saved["groups"].items():
        for f, cell in group.items():
            for letter, g in cell["endings"].items():
                for arm, t in g["outcomes"].items():
                    key = (label, f, letter, arm)
                    assert n[key, "wins"] == t["correct"]
                    assert n[key, "sum"] / 96 == pytest.approx(t["gap"])
            if f != "first":
                direct = cell["exact"]["clean"]
                target = cell["endings"]["J"]["outcomes"]["cut"]
                assert (direct["for"], direct["against"]) == (
                    target["lost"],
                    target["gained"],
                )
                assert len(cell["tests"]) == 28
