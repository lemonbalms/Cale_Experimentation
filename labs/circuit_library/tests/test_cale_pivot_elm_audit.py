"""Scalar raw-logit replay, separate six-order path sum and all paired probabilities."""

import itertools
import json

import numpy as np
from test_cale_pivot_flint_audit import state
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_elm as p

TOKENS = [
    "ad6dfa57067b142bd53b26f5b8f8580cf749d6af41fa868a2c6b91e1abf59409",
    "8d99595d83bbdb00804453c7d3fa60a2e7e1c70306c6c5277c032ce355caf6ab",
    "65c1844ffd1084a5617ae0883c6e6e19e129562efe5d6bab61d40fbc314cf25e",
]


def decision(rec, index):
    first, second = rec["values"][index]
    return rec["top"][index][0] if first > second else -1


def sources(raw, i, j):
    panel = p.PANELS[i // 8]
    start = i // 8 * 96
    for n, pair in enumerate(p.pairs()[start : start + 96]):
        idx = 2 * (n // 3) + int(pair[0][-1] != panel[j])
        word = pair[idx % 2]
        row = raw[n % 3]["rows"][i]
        truth = ord(word[-1 if i % 2 else 0]) - 33
        orig = decision(row["scores"][p.NATIVE], idx) == truth
        yield row, idx, word, truth, ord(panel[1 - j]) - 33, orig


def audit_bd(raw, i, cell, j, test):
    last, first = [list(sources(raw, q, j)) for q in (i, i - 1)]

    def scores(k, correct=False, rows=last):
        results = []
        for row, idx, _, truth, alt, orig in rows:
            win = decision(row["scores"][k], idx)
            results.append(int(win == truth if correct else orig and win == alt))
        return np.array(results)

    route = cell["route"]
    for k in ("15", "core", "core.7"):
        test(route, k + ".zero", scores(k))
        test(route, k + ".correct", scores(p.NATIVE, True), scores(k, True))
        test(route, k + ".first", scores(k), scores(k, rows=first))
        for s in ("plus", "minus"):
            test(
                route,
                k + "." + s,
                scores(k),
                scores(k.split(".")[0] + "." + s + (".7" if k.endswith(".7") else "")),
            )
    test(route, "restore.drop", scores("15"), scores("rest"))
    test(route, "restore.wins", scores("rest", True), scores("15", True))
    for s in ("plus", "minus"):
        test(route, "restore." + s, scores("back." + s), scores("rest"))
    assert cell["overlap"] == sum(scores("core") * scores("core.7"))
    ref = state(last, 0, j, None)
    main, a, b = [state(last, 0, j, p.MODE + s, "own") for s in p.old.SUFFIXES]
    edit = cell["edit"]
    assert edit["stable"] == sum(abs(ref[0, 2] - main[0, 2]) <= 1)
    assert edit["kept"] == sum(ref[0, 0] * main[0, 0])
    assert edit["first_kept"] == sum(
        state(first, 0, j, None)[0, 0] * state(first, 0, j, p.MODE, "own")[0, 0]
    )
    for t, path in enumerate(("live", "held"), 1):
        v = edit["paths"][path]
        assert v["original"] == sum(ref[t, 1]) and v["restored"] == sum(
            main[t, 0] * ref[t, 1]
        )
        for label, c in (("base", ref), ("plus", a), ("minus", b)):
            test(edit, path + ".restore." + label, main[t, 0], c[t, 0])
            test(edit, path + ".suppress." + label, c[t, 1], main[t, 1])
            test(
                edit,
                path + ".response." + label,
                c[0, 2] - c[t, 2],
                main[0, 2] - main[t, 2] + int(label == "base"),
            )


def read(rows, key, mask):
    pairs = []
    for rowset in rows:
        vals = []
        for r, n, word, _, other, ok in rowset:
            item = r["scores"][key] if mask == 7 else r["paths"][key][mask]
            winner = decision(item, n)
            target = ord(word[-1]) - 33
            gap = item["letters"][n][target - 32] - item["letters"][n][other - 32]
            third = winner not in (-1, target, other)
            listed = winner in {ord(c) - 33 for c in word}
            vals.append(
                [
                    gap,
                    ok and winner == other,
                    ok and gap < 0,
                    ok and winner == target,
                    ok and winner < 0,
                    ok and third and listed,
                    ok and third and not listed,
                ]
            )
        pairs.append(vals)
    return np.array(pairs, dtype=float).transpose(2, 0, 1)


def audit_ac(raw, i, rec, test, both):
    last, first = [[list(sources(raw, q, j)) for j in range(2)] for q in (i, i - 1)]
    native = read(last, p.NATIVE, 7)[0]
    other = read(first, p.NATIVE, 7)[0]
    both(rec, "native", native[1], native[0])
    assert native.mean(1).tolist() == rec["native"]
    context = {}
    for key in p.LEVELS:
        level = rec["levels"][key]
        y = []
        for mask, row in enumerate(level["masks"]):
            gap, t, flip, kept, tie, listed, outside = read(last, key, mask)
            for name, z in zip(
                ("T", "flip", "kept", "tie", "listed", "outside", "blocked"),
                (t, flip, kept, tie, listed, outside, flip - t),
                strict=True,
            ):
                assert z.sum(1).tolist() == row[name]
            v = native - gap
            y.append(v)
            assert (
                v.mean(1).tolist() == row["loss"] and gap.mean(1).tolist() == row["gap"]
            )
            if mask in (0, 7):
                context[f"{key}.{mask}.loss"] = v[0] - v[1]
                context[f"{key}.{mask}.T"] = t[0] - t[1]
            both(row, "post", gap[1], gap[0])
            for name, z in (("loss", v), ("T", t), ("flip", flip)):
                both(row, name, *z)
            for j, ch in enumerate("AC"):
                test(row, ch + ".zero", v[j])
            for s in ("first", "plus", "minus"):
                z = (
                    other - read(first, key, mask)[0]
                    if s == "first"
                    else native - read(last, key + "." + s, mask)[0]
                )
                both(row, "diff." + s, v[0] - v[1], z[0] - z[1])
                for j, ch in enumerate("AC"):
                    test(row, ch + "." + s, v[j], z[j])
        parts = {x: np.zeros_like(y[0]) for x in p.BITS}
        for order in itertools.permutations(parts):
            m = 0
            for name in order:
                next_mask = m + p.BITS[name]
                parts[name] += y[next_mask] - y[m]
                m = next_mask
        for name, z in parts.items():
            assert (z.mean(1) / 6).tolist() == level["writes"][name]["average"]
            for suffix, a in (("A", z[0]), ("C", z[1]), ("diff", z[0] - z[1])):
                both(level, name + "." + suffix, a, 0)
    return context


def test_replay_from_individual_decisions():
    raw = [
        json.loads((p.ROOT / f"pivot-430/elm-{j}.json").read_bytes()) for j in range(3)
    ]
    doc = json.loads((p.ROOT / "pivot-elm.json").read_bytes())
    assert doc["tokens"] == TOKENS == [rec["tokens"] for rec in raw]
    seen = set()

    def test(rec, key, x, y=0):
        a = rec["tests"][key]
        assert id(a) not in seen
        seen.add(id(a))
        audit_sign(a, x > y, x < y, 16384)

    def both(rec, key, x, y):
        test(rec, key + ".more", x, y)
        test(rec, key + ".less", y, x)

    for i in range(1, 8, 2):
        frame = doc["frames"][".".join(p.FRAMES[i][:2])]
        for j, k in enumerate("BD"):
            audit_bd(raw, i, frame["BD"]["cells"][k], j, test)
        plain, primed = [
            audit_ac(raw, i + 8 * g, frame[p.GROUPS[g]], test, both) for g in (1, 2)
        ]
        for k, v in plain.items():
            both(frame["context"], k, primed[k], v)
    assert len(seen) == doc["count"] == 6648
