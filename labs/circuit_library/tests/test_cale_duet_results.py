"""Recompute every contrast and check the link between input and projection edits."""

import pytest

from experiments.cale import duet_extra, duet_figure
from experiments.cale import duet_plan as p
from experiments.cale import duet_read as read
from experiments.cale import duet_report as report


def test_scores_curves_and_figure():
    main = report.main(p.ROOT)
    assert main == p.preflight.read(p.ROOT / "duet-report.json")
    head = read.main(p.ROOT)
    assert head == p.preflight.read(p.ROOT / "duet-read.json")
    assert len(main["hashes"]) == 12 and len(head["hashes"]) == 6
    extra = duet_extra.main(p.ROOT)
    assert extra == p.preflight.read(p.ROOT / "duet-extra.json")
    assert len(extra["hashes"]) == 12
    for g, v in extra["groups"].items():
        assert v["n"] == main["groups"][g]["first"]["all"]["bypass"]
        for r in v["changes"].values():
            assert r["still_new"] + r["back_to_old"] + r["neither"] == v["n"]
    for g, pair in p.COHORTS.items():
        group = main["groups"][g]
        assert all(group[s]["all"]["n"] == 96 for s in ("first", "second"))
        for key in read.EXPECT:
            result = head["groups"][read.PANELS[pair[0]]][key]
            assert result["new"] + result["old"] + result["ties"] <= 24
    assert duet_figure.render(p.ROOT) == (p.ROOT / "duet.html").read_text()


@pytest.mark.parametrize("file", ["edit-0.json", "head-0.json"])
def test_changes_to_receivers_or_transmitted_scores_break_replay(file, monkeypatch):
    original = p.preflight.read

    def altered(path):
        d = original(path)
        if path.name == file:
            if file.startswith("edit"):
                d["results"][0]["scores"]["l"][0] += 1
            else:
                d["scores"][0]["pass.all"][0] += 1
        return d

    monkeypatch.setattr(p.preflight, "read", altered)
    with pytest.raises(ValueError, match="edit source|projection replay"):
        read.main(p.ROOT)


def exact_tail(counts):
    """Quantile of the empirical 4-stratum bootstrap, using integer weights."""
    from math import comb

    assert len(counts) == 4 and all(0 <= n <= 24 for n in counts)
    dist = [1]
    for n in counts:
        nxt = [0] * (len(dist) + 24)
        for j in range(25):
            weight = comb(24, j) * n**j * (24 - n) ** (24 - j)
            for k, x in enumerate(dist):
                nxt[k + j] += x * weight
        dist = nxt
    assert sum(dist) == 24**96
    mass = 0
    for i, x in enumerate(dist):
        mass += x
        if mass * (40 * 2048) >= 24**96:
            return i
    raise AssertionError("missing quantile")


def test_discrete_tail_sensitivity_preserves_failed_gates():
    """Exploratory check only. Keep all original decisions and thresholds."""
    groups = p.preflight.read(p.ROOT / "duet-report.json")["groups"]
    for group, strict, cut in (("232", 8, 32), ("233", 7, 39)):
        stats = groups[group]["tests"]
        for key, offset, scale, expected in (
            ("incidence.above_tenth", 0.10, 1, strict),
            ("joint.cut.choice", 1, 2, cut),
        ):
            terms = stats[key]
            counts = [round((x + offset) * 24 / scale) for x in terms["panels"]]
            assert abs(scale * sum(counts) / 96 - offset - terms["mean"]) < 1e-8
            assert exact_tail(counts) == expected
            assert scale * expected / 96 - offset < 0 and not terms["pass"]


def test_exploratory_three_crossings_on_the_same_list():
    def wins(v, goal):
        return v[goal] == max(v) and v.count(max(v)) == 1

    for cohort, expected in (("232", 82), ("233", 83)):
        hits = 0
        for seed in p.COHORTS[cohort]:
            prompts = p.generate(seed)
            rows, _ = duet_extra.inspect(p.ROOT, seed)
            for i, z in enumerate(rows):
                old, new = (prompts[4 * i + j]["prompt_gold"] for j in (0, 1))
                hits += int(
                    wins(z["l"], old)
                    and wins(z["u1"], new)
                    and wins(z["pass.three"], new)
                    and wins(z["drop.35"], old)
                )
        assert hits == expected
