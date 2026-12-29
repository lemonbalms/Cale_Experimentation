import numpy as np
import pytest

from experiments.cale import span_plan as p


def test_fresh_first_option_predictions_and_disjoint_positions():
    assert p.unique() == 8976
    assert sorted(p.L + p.B + p.S + p.D + p.R) == list(range(-40, 0))
    assert len(p.J) == len(p.D) == len(p.OTHER) == 4 and set(p.OTHER) <= set(p.R)
    assert len(set(p.KEYS)) == 71
    for seed, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == seed
        rows = p.generate(seed)
        gold = p.predictions(rows)
        first = gold["first_ab"]
        assert len(first) == 192
        assert np.all(np.bincount([i // 32 for i in first]) == 4)
        for i in first:
            assert (gold["native"][i], gold["peer"][i]) == (0, 1)
            assert rows[i]["question"] == rows[i ^ 1]["question"]
            assert rows[i]["options"] == rows[i ^ 1]["options"]
            assert rows[i]["letters"][:2] == "AB" and rows[i ^ 1]["letters"][:2] == "BA"
    with pytest.raises(ValueError, match="unregistered"):
        p.generate(280340)
    with pytest.raises(ValueError, match="unassigned"):
        p.prior.generate(280350)


def test_requires_full_untouched_pair_and_both_backgrounds():
    from experiments.cale import span_data as data

    a = np.arange(len(p.KEYS) * 8 * 4, dtype=float).reshape(-1, 8, 4)
    by = dict(zip(p.KEYS, a, strict=True))
    by["full"][:] = a[0, np.arange(8) ^ 1]
    for cut in p.CUTS:
        for suffix in ("", ".fixed"):
            by[cut + ".rescue" + suffix][:] = by["l" + cut + suffix]
            by[cut + ".revert" + suffix][:] = by["l" + suffix]
    data.verify_scores(a, a[0].copy())
    for key in ("r.rescue", "j.revert.fixed", "full", "r.revert", "j.rescue.fixed"):
        bad = a.copy()
        bad[p.KEYS.index(key), 3, 2] += 1
        with pytest.raises(ValueError, match="replay|peer"):
            data.verify_scores(bad, a[0])


def test_weak_rotations_and_global_winners_cannot_pass_the_path_or_site():
    from experiments.cale import span_report as report

    a = np.tile([4.0, 0.0, 1.0, 1.0], (384, 1))
    b = a[:, [1, 0, 2, 3]]
    scores = {k: a for k in ("base", *p.ARMS)}
    for k in ("lj", "j.keep", "j.block0", "j.block1", "j.near"):
        scores[k] = b
    _, pass_gate = report.primary(scores)
    assert pass_gate["j_path"]["pass"] and pass_gate["j_site"]["pass"]
    assert not pass_gate["r_site"]["pass"]
    for k, v, key in [
        ("j.keep0", b, "j_path"),
        ("j.block1", a, "j_path"),
        ("j.n0", b, "j_site"),
        ("lr", b, "j_site"),
        ("lo", b, "j_site"),
    ]:
        assert not report.primary(scores | {k: v})[1][key]["pass"]
    wrong = np.tile([1.0, 3.0, 4.0, 0.0], (384, 1))
    assert not report.primary(scores | {"lj": wrong})[1]["j_site"]["pass"]


def test_every_panel_must_pass_even_on_a_positive_population_average():
    from experiments.cale import span_report as report

    a = np.repeat([0.0, 1.0, 1.0, 1.0], 96)
    row = report.tests({"mixed": a})["mixed"]
    assert row["mean"] == row["lower"] == 0.75 and not row["pass"]


def test_descriptive_tables_count_strict_conjunctions_and_do_not_coerce_ties():
    from experiments.cale import span_joint as j

    assert p.preflight.read(p.ROOT / "span-joint-plan.json") == j.PROTOCOL
    a = np.zeros(len(j.NEED), dtype=int)
    b = 1 - a
    expected = {k: np.array([int(set(u) <= set(k)) for u in j.NEED]) for k in j.CUBE}
    assert j.patterns(expected, a, b).tolist() == list(j.NEED)
    expected["ljr"][0] = 4
    assert j.patterns(expected, a, b)[0] == "other"
    with pytest.raises(ValueError, match="ambiguous"):
        j.patterns(expected, a, a)


def test_packing_rejects_rounding_and_agrees_with_bfloat16_bit_layout():
    import base64

    from experiments.cale import span_figure as f

    values = np.array([[0.0, 1.875, -3.75, 7.125]])
    words = np.frombuffer(base64.b64decode(f.pack(values)), dtype="<u2")
    assert ((words.astype("<u4") << 16).view("<f4") == values.ravel()).all()
    with pytest.raises(ValueError, match="loss"):
        f.pack(np.array([1.0001]))


def test_ab_ba_and_both_other_slots_keep_their_own_denominators():
    from experiments.cale import span_joint as joint
    from experiments.cale import span_report as report

    rows = [row for seed in p.COHORTS["210"] for row in p.generate(seed)]
    y = np.array(p.predictions(rows)["native"])
    base = np.eye(4)[y]
    swapped = base[np.arange(len(y)) ^ 1]
    z = {k: base for k in p.KEYS}
    for arm in (
        "lj",
        "ljr",
        "full",
        "j.keep",
        "j.rescue",
        "j.block0",
        "j.block1",
        "j.near",
    ):
        z[arm] = z[arm + ".fixed"] = swapped
    tab = report.describe({k: z[k] for k in ("base", *p.ARMS)}, rows)
    assert len(tab) == 8 and all(s["n"] == 384 for s in tab.values())
    assert tab["3-AB"]["scores"]["lj"]["original"] == 384
    for slot in range(2):
        for direction in range(2):
            panel = joint.panel(z, rows, slot, direction)
            assert panel["both"]["lj"] == 384 and panel["both"]["other"] == 0
            assert panel["cumulative_both"]["j"] == [384] * 5
    z["lj.fixed"] = base
    assert joint.panel(z, rows, 0, 0)["both"]["other"] == 384


def test_additive_threshold_can_flip_without_interaction_and_triples_are_measured():
    from experiments.cale import span_terms as terms

    a = np.zeros(384, dtype=int)
    b = 1 - a
    z = {
        k: np.tile([5.0, 0.0 if k == "base" else 2.0 * len(k), -1.0, -1.0], (384, 1))
        for k in ("base", "l", "j", "r", "lj", "lr", "jr", "ljr")
    }
    z["full"] = z["ljr"].copy()
    predicted = terms.measure(z, a, b)
    assert (
        predicted["additive"]["same_unique"] == 384
        and predicted["measured"]["peer"] == 384
    )
    assert predicted["three_way"]["absolute"] == 0
    z["ljr"][:, 1] -= 4.0
    changed = terms.measure(z, a, b)
    assert (
        changed["pairwise"]["same_unique"] == 0 and changed["three_way"]["mean"] == -4
    )
    assert (
        changed["context_by_order"]["r"]["mean"]
        == changed["context_by_order"]["j"]["mean"]
        == -2
    )
    assert changed["measured"]["different_from_full"] == 384
    with pytest.raises(ValueError, match="forbid joint"):
        terms.estimates(z)


def test_reciprocal_check_catches_permutation_and_pairing_in_the_wrong_direction():
    from experiments.cale import span_reciprocal as pair

    assert p.preflight.read(p.ROOT / "span-reciprocal-plan.json") == pair.PROTOCOL
    u = np.arange(8 * 4, dtype=float).reshape(8, 4)
    v = u[np.arange(8) ^ 1]
    z = {"base": u, "full": v, "d": u + 2, "ld": u + 3, "ljr": v + 2, "jr": v + 3}
    assert pair.reciprocal(z).tolist() == [1, 0, 3, 2, 5, 4, 7, 6]
    for name in ("full", "ljr", "jr"):
        with pytest.raises(ValueError, match="reciprocal"):
            pair.reciprocal(z | {name: u})


def test_heldout_context_requires_addition_and_reverse_on_the_same_pair():
    from experiments.cale import span_reciprocal as pair

    ix = np.arange(0, 768, 2)
    a = np.zeros(384, dtype=int)
    old = np.tile([4.0, 0.0, 1.0, 1.0], (768, 1))
    new = old[:, [1, 0, 2, 3]]
    native = old.copy()
    native[ix ^ 1] = new[ix ^ 1]
    z = {"base": native, "l": old, "lj": new, "lr": old, "j": old, "r": new}
    good = pair.compare(z, ix, a, 1 - a, "j")
    assert good["pass"] and good["counts"]["j"]["both"] == 384
    z["j"] = new
    bad = pair.compare(z, ix, a, 1 - a, "j")
    assert not bad["pass"] and bad["counts"]["j"]["both"] == 0


def test_two_displayed_examples_match_exact_scores_and_counterexample():
    from experiments.cale import span_data as d
    from experiments.cale.tandem_report import WIN

    rows, raw, _ = d.half(p.ROOT, 280350)
    assert rows[0]["list"] == ["97", "73", "41", "85"]
    assert rows[0]["id"] == "span-280350-0-0-0" and rows[8]["id"] == "span-280350-0-1-0"
    assert rows[0]["question"] == rows[8]["question"]
    scores = dict(zip(p.KEYS, raw, strict=True))
    arms = ["base", "l", "ls", "lb", "lj", "j.block", "j.keep"]
    assert [scores[a][0, :2].tolist() for a in arms] == [
        [16.875, 6.65625],
        [14.375, 6.90625],
        [14.0625, 8.125],
        [15.6875, 18.25],
        [15.9375, 16.25],
        [15.375, 7],
        [16, 20.625],
    ]
    assert [WIN(scores[a][:1])[0] for a in arms] == [0, 0, 0, 1, 1, 0, 1]
    for arm, gap in [("lj", 0.375), ("lr", 9.875)]:
        assert scores[arm][8, 0] - scores[arm][8, 1] == gap
    assert [WIN(scores[a][8:9])[0] for a in ("lj", "lr", "j.keep", "r.keep")] == [
        0,
        0,
        1,
        0,
    ]


def test_report_distinguishes_path_recovery_from_the_reverse_prompt():
    from experiments.cale import preflight

    read = preflight.read
    report = read(p.ROOT / "span-audit.json")
    assert {k for k, passed in report["replicated"].items() if passed} == {
        "bracket",
        "j_site",
        "j_path",
    }
    joint = read(p.ROOT / "span-joint.json")
    reciprocal = read(p.ROOT / "span-reciprocal.json")
    for key, section, n, both, strict, pairs in (
        ("210", "discovery", 293, 284, 19, [201, 34, 0, 220]),
        ("211", "test", 288, 280, 21, [207, 19, 0, 227]),
    ):
        first = report["studies"][key]["live"]["panels"]["1-AB"]
        assert first["chains"]["j"]["changed"] == n
        assert first["chains"]["j"]["both"] == both
        counts = joint[key]["panels"]["1-AB"]["cumulative_both"]["j"]
        assert counts[-1] == strict < both < n < first["n"] == 384
        assert reciprocal[section]["pass"]
        panels = reciprocal[section]["panels"]
        assert [
            panels[slot]["counts"][k]["both"] for slot in ("1", "2") for k in ("j", "r")
        ] == pairs
