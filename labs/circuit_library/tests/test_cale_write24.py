"""A held-out failure, a mere score difference, or a replay mismatch vetoes attribution."""

import numpy as np
import pytest

from experiments.cale import lab_plan, preflight
from experiments.cale import write24_plan as p
from experiments.cale import write24_report as r


def design():
    y = np.zeros((96, 2, 16), dtype=int)
    swapped = y + 1
    base = np.eye(4)[y]
    edit = np.eye(4)[swapped]
    z = dict.fromkeys(p.BRANCHES, base)
    for k in ("m1", "m3", "m5", "m7", "cut.n0", "cut.n1"):
        z[k] = edit
    return z, y, swapped


def test_registered_sources_and_cpu_reconstruction_are_bound():
    assert p.PLAN == preflight.read(p.parent.ROOT / "write24-plan.json")
    replay = preflight.read(p.parent.ROOT / "write24-cpu.json")
    assert replay["model"] == preflight.REVISION and replay["plan"] == lab_plan.digest(
        p.PLAN
    )
    assert replay["shape"] == [8, 6, 8192] and replay["branches"] == len(p.ARMS) == 26
    assert (
        replay["exact_native"] and replay["exact_keep"] and replay["forward_unchanged"]
    )
    assert replay["max_rotation_error"] <= 1e-9


def test_only_joint_primary_and_path_pass_at_both_placements_permits_analysis():
    def decision():
        return {p.MODE: {"primary": True, "path": True, "route": True}}

    groups = {
        g: {"layouts": {v: {"placements": decision()} for v in ("live", "fixed")}}
        for g in p.parent.COHORTS
    }
    audit = {
        "rules": p.PLAN["parent"],
        "groups": groups,
        "joint": {"placements": {"live_fixed": decision()}},
    }
    p.parent_gate(audit)
    groups["207"]["layouts"]["fixed"]["placements"][p.MODE]["path"] = False
    with pytest.raises(ValueError, match="unconfirmed"):
        p.parent_gate(audit)


def test_perfect_residual_path_including_exact_intersections_and_effects():
    z, y, swapped = design()
    audit = r.grade(z, y, swapped, z["m7"])
    assert len(audit["tests"]) == 52 and audit["placements"]["both"]
    assert audit["switches"] == audit["pass_and_cut"] == 3072
    assert audit["arms"]["m1"]["intact_donor_choice"] == 3072
    assert audit["arms"]["m6"]["reset_switch"] == 3072
    for result in audit["effects"].values():
        assert result["residual"] == 2 and sum(abs(v) for v in result.values()) == 2


def test_attention_only_and_redundant_routes_fail_residual_attribution():
    z, y, swapped = design()
    z["m2"] = z["m7"]
    assert not r.contrasts(z, y, swapped)["pass.closer.m2.choice"].any()
    z["m6"] = z["m7"]
    result = r.grade(z, y, swapped, z["m7"])
    assert not result["placements"]["pass"] and not result["placements"]["cut"]
    assert result["pass_and_cut"] == 0


def test_tied_control_and_wrong_restoration_cannot_count_as_success():
    z, y, swapped = design()
    z["pass.n1"] = z["m1"]
    z["m6"] = np.eye(4)[y + 2]
    z["m6"][:1] = 0
    result = r.grade(z, y, swapped, z["m7"])
    assert not result["placements"]["both"]
    assert result["arms"]["m6"]["other"] == 3040
    assert result["arms"]["m6"]["ties"] == 32
    assert result["arms"]["m6"]["reset_switch"] == 0
    assert not result["tests"]["pass.beats.pass.n1.choice"]["pooled"]["pass"]


def test_outcome_interactions_only_appear_when_components_combine():
    v = {f"m{i}": np.array([float((i & 5) == 5)]) for i in range(8)}
    terms = r.effects(v)
    assert terms["residual+experts"] == 1 and sum(abs(x) for x in terms.values()) == 1


def test_every_fixed_and_locked_endpoint_is_replayed_on_all_four_logits():
    x = {k: np.zeros((8, 4)) for k in p.KEYS}
    source = {k: np.zeros((8, 4)) for k in p.parent.KEYS}
    r.validate(x, source)
    x["lock.m7.fixed"][3, 2] = 1e-4
    with pytest.raises(ValueError, match="endpoint replay"):
        r.validate(x, source)
