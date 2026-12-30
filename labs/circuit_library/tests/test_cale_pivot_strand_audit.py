"""Independent raw endpoint audit. Rebuild binary outcomes before using any aggregates."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_filament, pivot_spine, pivot_strand, pivot_tandem


def audit_sign(rec, a, b, family):
    d = a.astype(int) - b.astype(int)
    yes, no = int((d > 0).sum()), int((d < 0).sum())
    tail = sum(comb(yes + no, k) for k in range(no + 1)) / 2 ** (yes + no)
    blocks = [int(sum(d[k : k + 24])) for k in range(0, 96, 24)]
    assert rec == {
        "for": yes,
        "against": no,
        "p": tail,
        "blocks": blocks,
        "pass": min(blocks) > 0 and tail < 0.025 / family,
    }


def replay(plan, raw, d, frame, j):
    panel = plan.PANELS[frame // 8]
    name = ".".join((panel, *plan.FRAMES[frame % 8]))
    start = frame // 8 * 96
    rows = plan.pairs()[start : start + 96]
    indices = [
        2 * (i // 3) + int(pair[0][-1] != panel[j]) for i, pair in enumerate(rows)
    ]
    alt = ord(panel[j ^ 1]) - 33
    out = {}
    for k in plan.ARMS:
        wins = []
        donor = []
        ties = []
        leads = []
        gaps = []
        for i, (idx, pair) in enumerate(zip(indices, rows, strict=True)):
            s = raw[i % 3]["rows"][frame]["scores"][k]
            label = ord(panel[j] if frame % 2 else pair[0][0]) - 33
            winner = s["top"][idx][0]
            first, second = s["values"][idx]
            letters = s["letters"][idx]
            wins.append(first > second and label == winner)
            donor.append(first > second and winner == alt)
            ties.append(first == second)
            leads.append(letters[label - 32] - (second if winner == label else first))
            gaps.append(letters[ord(panel[0]) - 65] - letters[ord(panel[1]) - 65])
        c = np.array(wins)
        original = c if k == plan.NATIVE else out[plan.NATIVE]["C"]
        switch = original & donor
        item = d["frames"][name]["scores"][k][panel[j]]
        assert sum(donor) == item["donor"] and sum(ties) == item["top_ties"]
        assert c.sum() == item["wins"] and switch.sum() == item["T"]
        assert (original & c).sum() == item["kept"]
        assert np.isclose(np.mean(leads), item["lead"], atol=1e-10, rtol=0)
        assert np.isclose(np.mean(gaps), item["diff"], atol=1e-10, rtol=0)
        out[k] = {"C": c, "T": switch, "gap": np.mean(gaps)}
    return out


def primary(plan, cell, first, last, checksign):
    n, f = plan.NATIVE, plan.FULL

    def t(k):
        return last[k]["T"]

    def c(k):
        return last[k]["C"]

    for k in (f, *plan.PROBES):
        rec = cell["tests"][k]
        front = rec["forward"]
        checks = [
            ("aboveZero", t(n)),
            ("aboveFirst", first[k]["T"]),
            ("plus", t(k + ".plus")),
            ("minus", t(k + ".minus")),
        ]
        for label, other in checks:
            checksign(front[label], t(k), other)
        checksign(front["loss"], c(n), c(k))
        if k != f:
            back = rec["reverse"]
            _, rest, b = plan.PROBES[k]
            checksign(back["drop"], t(f), t(rest))
            checksign(back["correct"], c(rest), c(f))
            for sense in ("plus", "minus"):
                checksign(back[sense], t(b + "." + sense), t(rest))
    for cue, vals in (("first", first), ("last", last)):
        for k in plan.ARMS[1:]:
            for v in ("T", "C"):
                sec = cell["secondary"][cue + "." + k + "." + v]
                checksign(sec["loss"], vals[n][v], vals[k][v])
                checksign(sec["gain"], vals[k][v], vals[n][v])
    if plan is pivot_filament:
        for x, y in (("axis", "constant"), ("constant", "axis")):
            checksign(cell["comparison"][x], t(x), t(y))
    if plan is pivot_tandem:
        for rec, k in zip(cell["pair"]["singles"], ("1", "4"), strict=True):
            checksign(rec, t("5"), t(k))
        delta = t("5").astype(int) - t("1") - t("4")
        assert sum(delta) == cell["pair"]["excess"]
        # Independently multiply the four empirical generating functions.
        prob = np.array([1], dtype=object)
        for block in delta.reshape(4, 24):
            bins = np.bincount(block + 2, minlength=4).astype(object)
            for _ in range(24):
                prob = np.convolve(prob, bins)
        threshold = next(
            i for i, v in enumerate(prob.cumsum()) if v * (40 * plan.FAMILY) >= 24**96
        )
        assert (threshold - 192) / 96 == cell["pair"]["lower"]
        return 1
    return 0


def downstream(plan, cell, first, last, checksign):
    n = plan.NATIVE

    def compare(k, a, b):
        for v in ("T", "C"):
            rec = cell["tests"][k]
            checksign(rec[v + ".up"], last[a][v], last[b][v])
            checksign(rec[v + ".down"], last[b][v], last[a][v])

    compare("prefix", n + ".prefix", n)
    for key in plan.SOURCES:
        off = key + ".live0"
        compare(key + ".open", key, off)
        compare(key + ".prefix", key + ".prefix", key)
        for bit in (1, 2, 4):
            compare(f"{key}.drop{bit}", key, f"{key}.live{7 - bit}")
            compare(f"{key}.only{bit}", f"{key}.live{bit}", off)
        rec = cell["tests"][key + ".closed"]
        checksign(rec["switch"], last[off]["T"], last[n]["T"])
        checksign(rec["overFirst"], last[off]["T"], first[off]["T"])
        checksign(rec["loss"], last[n]["C"], last[off]["C"])
    return 0


@pytest.mark.parametrize(
    ("num", "name", "plan"),
    [
        (414, "strand", pivot_strand),
        (415, "filament", pivot_filament),
        (416, "spine", pivot_spine),
        (417, "tandem", pivot_tandem),
    ],
)
def test_independent_label_and_tail_audit(num, name, plan):
    d = json.loads((plan.ROOT / f"pivot-{name}.json").read_text())
    raw = [
        json.loads((plan.ROOT / f"pivot-{num}/{name}-{i}.json").read_text())
        for i in range(3)
    ]
    count = 0

    def checksign(rec, a, b):
        nonlocal count
        audit_sign(rec, a, b, plan.FAMILY)
        count += 1

    for i in range(0, 24, 2):
        for j, ch in enumerate(plan.PANELS[i // 8]):
            cell = d["cells"][
                ".".join((plan.PANELS[i // 8], *plan.FRAMES[i % 8][:2], ch))
            ]
            pair = [replay(plan, raw, d, k, j) for k in (i, i + 1)]
            fn = downstream if num == 416 else primary
            extra = fn(plan, cell, *pair, checksign)
            count += extra
    assert count == d["count"]
