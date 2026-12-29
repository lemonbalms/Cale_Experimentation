from types import SimpleNamespace

import pytest

from experiments.cale import shelf_plan as p


def test_two_verification_prompts_have_no_dependency_on_answer_letters():
    rows = p.panel()
    assert len(rows) == 960 and len({s for r in rows for s in p.prompts(r)}) == 2880
    for row in rows:
        choice, good, bad = p.prompts(row)
        assert "[A]" in choice and all("[A]" not in s for s in (good, bad))
        assert (
            good.split("Proposed answer: ")[1].splitlines()[0]
            == row["options"][row["gold"]]
        )
        assert (
            bad.split("Proposed answer: ")[1].splitlines()[0]
            == row["options"][row["foil"]]
        )
    assert p.kit(p.ROOT)["components"] == {
        "code": 12333,
        "math": 18482,
        "intent": 18093,
    }


def test_all_bundle_combinations_recover_the_original_after_each_condition():
    torch = pytest.importorskip("torch")
    from experiments.cale import shelf_gpu as gpu

    gu = torch.ones(1, 12, 3, dtype=torch.bfloat16)
    down = torch.ones(1, 3, 6, dtype=torch.bfloat16)
    v = torch.ones(2, 3, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=SimpleNamespace(gu=gu, down=down)),
        self_attn=SimpleNamespace(v_proj=SimpleNamespace(weight=v)),
    )
    parts = {
        name: gpu.kit.extract(gu, down, torch.tensor([i]))
        for i, name in enumerate(
            [g + "." + kind for g in p.MASKS for kind in ("candidate", "control")]
        )
    }
    patches = {
        k: torch.ones_like(v, dtype=torch.int16) for k in ("erase", "sham1", "sham2")
    }
    for tag in p.STEMS + p.TAILS:
        with gpu.variant(layer, parts, patches, tag):
            off = (
                0
                if tag in ("clean", "reload") or tag.startswith("readout.")
                else 3
                if tag.startswith("union.")
                else 1
            )
            assert int((gu == 0).sum()) == off * 6 and int((down == 0).sum()) == off * 3
            assert bool((v != 1).any()) == (tag in p.TAILS)
        assert (
            bool((v == 1).all()) and bool((gu == 1).all()) and bool((down == 1).all())
        )
