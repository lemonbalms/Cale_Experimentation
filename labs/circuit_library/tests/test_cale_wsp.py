"""Check separation of roles, paired gates, measured interventions and recovery."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import full, preflight
from experiments.cale import wsp_harness as harness
from experiments.cale import wsp_plan as plan


def test_practice_development_and_guard_are_disjoint_and_frozen(tmp_path):
    packed = tmp_path / "packed.json"
    full.dump(packed, {"mask": "55-blend", "revision": preflight.REVISION})
    root = tmp_path / "study"
    plan.freeze(root, tmp_path)
    data = [plan.panel(root, p) for p in ("practice", "dev", "guard")]
    assert list(map(len, data)) == [15, 12, 18]
    assert len({r["prompt"] for rows in data for r in rows}) == 45
    with pytest.raises(FileExistsError):
        plan.freeze(root, tmp_path)
    full.dump(root / "guard.json", data[0])
    with pytest.raises(ValueError):
        plan.panel(root, "guard")


def test_reserved_budget_survives_restart_and_rejects_phase_changes(tmp_path):
    path = tmp_path / "book.json"
    book = harness.PassBook(path, "a", {"x": 1})
    book.reserve("x", "failed-forward", 2)
    with pytest.raises(ValueError, match="exhausted"):
        harness.PassBook(path, "a", {"x": 1}).reserve("x", "retry", 1)
    with pytest.raises(ValueError):
        harness.PassBook(path, "a", {"x": 2})
    with pytest.raises(ValueError):
        book.reserve("unknown", "retry", 1)
    assert len(book.load_state()["log"]) == 1


def test_no_credit_for_conflicting_or_truncated_sort_answers():
    task = {"gold": "12, 13, 14, 15", "split": "sort"}

    def grade(text, status="ok"):
        return plan.grade({"answer": text, "status": status}, task)

    assert grade("[12,13,14,15]") == (False, True)
    assert grade(task["gold"], "limit") == (False, False)
    assert grade("12,13,15,14\n" + task["gold"]) == (True, False)


def test_normalization_keeps_original_raw_answer():
    r = {"answer": "**12**", "status": "ok", "tokens": 9, "id": "A"}
    q = {"id": "A", "split": "math", "gold": "12"}
    assert not plan.score([r], [q])[0]["strict"]
    assert plan.score([r], [q], True)[0]["strict"]
    assert r["answer"] == "**12**"
    with pytest.raises(ValueError):
        plan.score([r], [q | {"id": "B"}])


def test_net_gain_never_hides_individual_losses_or_timeouts():
    a = {"item": 1, "group": "sort", "content": True, "cut": False}
    b = a | {"item": 2, "group": "math", "content": False}
    assert not plan.passed([a, b], [a | {"content": False}, b | {"content": True}])
    assert not plan.passed([a, b], [a, b | {"cut": True}])
    with pytest.raises(ValueError):
        plan.passed([a, b], [b, a])


def test_ledger_statistics_are_paired_and_reproducible():
    a = [
        {"item": 1, "strict": True, "n_tokens": 2, "cut": False},
        {"item": 2, "strict": False, "n_tokens": 5, "cut": False},
    ]
    b = [a[0], a[1] | {"strict": True, "n_tokens": 3}]
    pairs = [({"with_edit": "a"}, a), ({"with_edit": "b"}, b)]
    assert harness.choice_stats(a, pairs, 100) == harness.choice_stats(a, pairs, 100)
    assert harness.paired_lengths(a, b)["tokens_diff"] == -1


def backend():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.cale import wsp_edit, wsp_search

    return torch, wsp_edit, wsp_search


def test_top_channels_are_nested_and_blend_preserves_common_members(tmp_path):
    _, edit, search = backend()
    valid = np.ones((1, 3, 16), bool)
    valid[0, 0, 0] = False
    one = np.arange(48, dtype=np.float32).reshape(valid.shape)
    two = one[..., ::-1]
    a, b = [edit.pick(x, valid, 0.85) for x in (one, two)]
    assert not (a & ~edit.pick(one, valid, 0.95)).any()
    both = edit.compose([a, b], [one, two], valid, 0.95)
    assert not ((a & b) & ~both).any() and not (both & ~valid).any()
    meta = search.save_mask(tmp_path, "thing", both)
    assert np.array_equal(search.fetch(tmp_path, meta, valid), both)
    (tmp_path / meta["name"]).write_bytes(b"invalid")
    with pytest.raises(ValueError):
        search.fetch(tmp_path, meta, valid)


def test_selection_cannot_be_reopened(tmp_path):
    _, _, search = backend()
    full.dump(tmp_path / "plan.json", {})
    obj = {"plan": plan.digest({}), "policy": "brief"}
    search.seal(tmp_path, obj)
    assert search.selected(tmp_path) == obj
    with pytest.raises(ValueError):
        search.seal(tmp_path, obj | {"policy": "base"})
    full.dump(tmp_path / "selection.json", {})
    with pytest.raises(ValueError):
        search.selected(tmp_path)


def test_policy_blocks_embedding_scaling_and_out_of_scope_writes():
    torch, _, _ = backend()
    x = torch.ones(2, 3)
    for name in (
        "lm_head",
        "embed_tokens",
        "layers.1.experts.gate",
        "layers.1.experts.down",
    ):
        with pytest.raises(ValueError):
            harness.check_edit_allowed({name: x * 2}, {name: x})


def test_patch_and_mask_restore_on_exception_and_reject_nan():
    torch, edit, _ = backend()
    g = torch.Generator().manual_seed(0)

    def layer():
        x = torch.randn(40, 16, generator=g).bfloat16()
        return SimpleNamespace(
            gate=x.clone(), down=x.clone(), lookup=torch.arange(40).view(5, 8)
        )

    w = SimpleNamespace(layers=[layer(), layer()])
    directions = [(1, i, torch.arange(32), torch.ones(16) / 4) for i in (0, 1)]
    orig = [m.down.clone() for m in w.layers]
    patch = edit.build(w, directions, 0.5)
    mask = edit.parent(w)
    mask[0, 0, 0] = False
    with pytest.raises(RuntimeError, match="stop"), edit.apply(w, patch, mask):
        assert not torch.equal(orig[0], w.layers[0].down)
        assert not w.layers[0].gate[0].count_nonzero()
        raise RuntimeError("stop")
    patch["1.rows"][0, 0] = float("nan")
    with pytest.raises(ValueError), edit.apply(w, patch):
        pytest.fail("unexpected execution")
    for m, x in zip(w.layers, orig, strict=True):
        assert torch.equal(x, m.down) and torch.equal(x, m.gate)


def test_replay_uses_original_positions_weights_and_omits_prompt():
    torch, _, _ = backend()
    from experiments.cale.wsp_trace import divergence, route_moments

    z = torch.tensor([[4.0], [2.0], [9.0]])
    ids = torch.tensor([0, 0, 1])
    perm = torch.tensor([2, 1, 0])
    weights = torch.tensor([[1.0], [0.5], [0.25]])
    energy, signed = route_moments((2, 1), 1, 2, z, ids, perm, weights)
    assert np.array_equal(energy, [[1.0], [0.0]]) and np.array_equal(signed, energy)
    assert divergence([2, 3], [2, 4]) == 1


def test_decimal_processor_stops_repeated_digits_and_leaves_other_domains_unchanged():
    torch, _, _ = backend()
    from experiments.cale.wsp_worker import DecimalAnswer

    tok = SimpleNamespace(
        encode=lambda text, **kw: [12 if text == "</think>" else 11],
        get_vocab=lambda: {str(i): i for i in range(10)},
    )
    decoder = DecimalAnswer(tok, [True, False], "cpu", 10)

    def advance(token, preferred):
        logits = torch.zeros(2, 13)
        logits[:, preferred] = 5.0
        prev = logits[1].clone()
        x = decoder(torch.tensor([[token], [token]]), logits)
        assert torch.equal(x[1], prev)
        return int(x[0].argmax())

    assert [advance(t, 2) for t in (12, 11, 2, 2)] == [11, 2, 2, 10]
    assert [advance(t, p) for t, p in ((12, 1), (11, 1), (1, 12))] == [11, 1, 10]


def test_off_mode_has_no_missing_think_penalty():
    backend()
    from experiments.cale.wsp_worker import reply

    tok = SimpleNamespace(decode=lambda *_args, **_kwargs: "13")
    assert reply(tok, [2, 3, 10], [10], True) == ("13", 2, "ok")
    assert reply(tok, [2, 3, 10], [10], False) == ("", 2, "empty")
    assert reply(tok, [2, 3], [10], True) == ("", 2, "limit")


def test_cue_only_emits_constant_markers_then_model_selected_digits(tmp_path):
    torch, _, _ = backend()
    from experiments.cale import wsp_cue

    def encode(text, **kwargs):
        return {"</think>": [12], "\n\n": [11], wsp_cue.PREFIX: [13, 14]}[text]

    tok = SimpleNamespace(
        encode=encode, get_vocab=lambda: {str(i): i for i in range(10)}
    )
    decoder = wsp_cue.Cue(tok, [True, False], "cpu", 10)
    outs = []
    for token, preferred in ((12, 3), (13, 3), (14, 7), (7, 8), (8, 2)):
        logits = torch.zeros(2, 15)
        logits[:, preferred] = 3.0
        result = decoder(torch.tensor([[token], [token]]), logits)
        outs.append(int(result[0].argmax()))
        assert int(result[1].argmax()) == preferred
    assert outs == [13, 14, 7, 8, 10]
    full.dump(tmp_path / "plan.json", {"rules": plan.RULES})
    full.dump(tmp_path / "opened.json", {})
    with pytest.raises(ValueError):
        wsp_cue.register(tmp_path)


def test_guard_rejects_winner_instead_of_picking_next_best():
    from experiments.cale import wsp_report

    sel = {"policy": "off", "best_edit": "weak", "blend": None, "specialists": {}}
    old = [
        {
            "item": i,
            "content": True,
            "cut": False,
            "strict": True,
            "group": "math",
            "n_tokens": 10,
        }
        for i in range(40)
    ]
    labels = ["base", "off", "brief", "weak", "random", "combined"]
    reg = {k: old for k in labels}
    guard = {k: old[:18] for k in labels}
    timing = dict.fromkeys(labels, 10)
    assert wsp_report.decisions(sel, guard, reg, timing)["promoted_policy"] == "off"
    guard["off"] = [old[0] | {"content": False}, *old[1:18]]
    assert wsp_report.decisions(sel, guard, reg, timing)["promoted_policy"] is None
    assert not wsp_report.targets(old, 60.01)["seconds"]


def test_archive_names_cannot_escape_and_evidence_has_no_timeout_credit():
    from experiments.cale import wsp_library, wsp_report

    for bad in ("../math-85", "foo", "sort-100", "/sort-85"):
        with pytest.raises(ValueError):
            wsp_library.check_name(bad)
    with pytest.raises(ValueError):
        wsp_report.check_rows(
            {
                "base": [
                    {
                        "item": "a",
                        "group": "capital",
                        "content": True,
                        "strict": False,
                        "cut": True,
                        "n_tokens": 512,
                    }
                ]
            }
        )


def test_alias_check_is_exploratory_and_leaves_frozen_grade_intact():
    from experiments.cale import wsp_audit

    row = {
        "id": "a",
        "split": "capital",
        "gold": "Luxembourg",
        "prompt": "What is the capital of Luxembourg?",
    }
    answer = {"id": "a", "status": "ok", "tokens": 2, "answer": "Luxembourg City"}
    assert wsp_audit.sensitivity([answer], [row]) == {
        "content_with_city_alias": 1,
        "strict_without_bold": 0,
    }
    assert not plan.score([answer], [row])[0]["content"]
