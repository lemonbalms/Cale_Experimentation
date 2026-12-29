"""Recount redirection outcomes from scratch in the original panel order."""

from experiments.cale import locus_redirect as p


def test_historical_counterfactual_targets_are_different_for_each_swap():
    table = p.main(p.ROOT)
    assert table == p.preflight.read(p.ROOT / "locus-redirect.json")
    cases = [None] * 48
    for j in range(3):
        raw = p.preflight.read(p.ROOT / p.PANEL / f"redirect-{j}.json")
        cases[j::3] = raw["rows"]
    for kind in p.KINDS:
        both = [True] * 48
        for word in p.MAPS:
            ref = table["effects"][word][kind]
            for j, code in enumerate(("0", "1", "2", "3", "l", "u1")):
                target = kept = 0
                gaps = []
                for i, r in enumerate(cases):
                    a, b = ("AB", "AC", "AD", "BC", "BD", "CD")[i % 6]
                    original = "ABCD".index((a, b, b, a, a, b)[j])
                    new = "ABCD".index(word[original])
                    z = r[word + "." + kind][code]
                    gap = z[new] - max(x for t, x in enumerate(z) if t != new)
                    target += int(gap > 0)
                    gaps.append(gap)
                    kept += int(z[original] == max(z) and z.count(z[original]) == 1)
                    if j < 2:
                        both[i] &= gap > 0
                assert target == ref["target"][j] and kept == ref["retained"][j]
                assert round(sum(gaps) / 48, 8) == ref["margins"][j]
        assert sum(both) == table["all_maps"][kind]["paired"][0]
        assert [i + 1 for i, t in enumerate(both) if t] == table["all_maps"][kind][
            "first_rows"
        ]


def test_descriptive_source_letter_breakdown_accounts_for_each_response_once():
    cases = [None] * 48
    for j in range(3):
        cases[j::3] = p.preflight.read(p.ROOT / p.PANEL / f"redirect-{j}.json")["rows"]
    groups = {c: [] for c in "ABCD"}
    for i, row in enumerate(cases):
        ab = ("AB", "AC", "AD", "BC", "BD", "CD")[i % 6]
        for pos, c in enumerate(ab):
            hits = set()
            for word in ("BADC", "CDAB", "DCBA"):
                z = row[word + ".write"][str(pos)]
                dest = word["ABCD".index(c)]
                if z.count(max(z)) == 1 and "ABCD"[z.index(max(z))] == dest:
                    hits.add(dest)
            groups[c].append(hits)
    assert all(len(group) == 24 for group in groups.values())
    # These are descriptive cross-tabs of the reused 238a prompts only.
    assert [
        [sum(dest in t for t in group) for dest in "ABCD"] for group in groups.values()
    ] == [[0, 0, 0, 1], [24, 0, 24, 24], [24, 18, 0, 22], [24, 15, 21, 0]]
    assert [sum(len(t) == 3 for t in group) for group in groups.values()] == [
        0,
        24,
        18,
        13,
    ]
