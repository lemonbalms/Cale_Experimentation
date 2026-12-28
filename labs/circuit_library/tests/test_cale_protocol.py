"""Regression checks for the offline Qwen4 study, independent of model weights."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import (
    audit,
    directions,
    full,
    pilot,
    preflight,
    protocol,
    report,
)


def test_format_audit_keeps_strict_score_and_rejects_incomplete_or_ambiguous(tmp_path):
    rows = [
        {"id": r["id"], "answer": r["gold"], "status": "ok"}
        for r in protocol.items()
        if r["split"] != "trace"
    ]
    rows[0]["answer"] = "**Answer: 12**"
    rows[1]["answer"] = "11 or 12"
    rows[2]["status"] = "limit"
    rows[20]["answer"] = "Final answer: **Tokyo**"
    rows[21]["answer"] = "Rome\nNo answer."
    path = tmp_path / "answers.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    result = audit.scoring(path)
    assert result["strict"] == {"math": 17, "capital": 18}
    assert result["formatted"] == {"math": 18, "capital": 19}
    assert result["extra"] == ["math-01", "capital-01"]
    assert result["failed"] == 1
    assert audit.plain_last_line(r"$\boxed{42}$") == "42"


def test_audit_replays_every_mask_and_rejects_wrong_seed(tmp_path, monkeypatch):
    shape = (2, 10, 10)
    monkeypatch.setattr(protocol, "SHAPE", shape)
    monkeypatch.setattr(report, "SHAPE", shape)
    full.dump(tmp_path / "complete.json", {"evaluations": 1000})
    full.dump(
        tmp_path / "run.json", {"source": full.fingerprint(), "revision": full.REVISION}
    )
    tasks = list(protocol.items())
    (tmp_path / "traces.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "tokens": 17}) for r in tasks[:5])
    )
    answers = "\n".join(
        json.dumps({"id": r["id"], "answer": r["gold"], "status": "ok"})
        for r in tasks[5:]
    )
    (tmp_path / "baseline.jsonl").write_text(answers)
    for n in (1, 3, 5):
        np.save(tmp_path / f"t{n}.npy", np.ones(shape, dtype=np.float32))
    full.build_masks(tmp_path)
    for name, cut in full.jobs():
        folder = tmp_path / name
        (folder / f"prune-{cut}.jsonl").write_text(answers)
    for folder in tmp_path.iterdir():
        if folder.is_dir():
            (folder / "report.md").write_text(report.table(folder))
    assert len(audit.audit(tmp_path)) == 25
    folder = tmp_path / "random-101"
    for cut in protocol.CUTS:
        file = f"prune-{cut}.npz"
        (folder / file).write_bytes((tmp_path / "random-202" / file).read_bytes())
    (folder / "report.md").write_text(report.table(folder))
    with pytest.raises(ValueError, match="scores or seed"):
        audit.audit(tmp_path)


def test_direction_overlap_distinguishes_signed_angle_and_projection():
    stats = directions.measure([[1, 0, -4], [0, 5, 0]])
    assert stats["pairs"] == 3
    assert stats["within_5_deg_of_orthogonal"] == 2
    assert stats["upper_median_overlap"]["angle_deg"] == pytest.approx(90)
    assert stats["max_overlap"] == {
        "channels": [0, 2],
        "angle_deg": 180,
        "squared_projection": 1,
    }
    pair = directions.measure([[1, 3], [0, 4]])["max_overlap"]
    assert pair["angle_deg"] == pytest.approx(53.13010235)
    assert pair["squared_projection"] == pytest.approx(0.36)


@pytest.mark.parametrize("bad", [[[1]], [[1, 0]], [[1, np.nan]], [1, 2]])
def test_direction_requires_two_finite_nonzero_columns(bad):
    with pytest.raises(ValueError):
        directions.measure(bad)


def test_expert_columns_use_bf16_output_dimension_and_skip_self_pairs():
    bits = np.zeros((2048, 512), dtype="<u2")
    np.fill_diagonal(bits, 0x3F80)
    bits[:, 511] = bits[:, 0]
    result = directions.first_expert(bits.tobytes())
    assert result["pairs"] == 130816
    assert result["within_5_deg_of_orthogonal"] == 130815
    assert result["max_overlap"]["channels"] == [0, 511]


def test_complete_grid_starts_with_primary_and_three_controls():
    jobs = full.jobs()
    assert jobs[:4] == [
        (s, 87.5) for s in ("t5", "random-101", "random-202", "random-303")
    ]
    assert len(jobs) == len(set(jobs)) == 24
    assert Counter(c for _, c in jobs) == {c: 6 for c in protocol.CUTS}
    assert set(full.device_map().values()) == {0, 1, 2, 3}


def test_accelerate_parent_cannot_move_ngram_embedding_to_another_gpu():
    mapping = full.device_map()
    assert mapping["model.language_model.layers.1"] == 1
    assert list(mapping.values()).count(1) == 1
    assert not any(
        child.startswith(parent + ".") for parent in mapping for child in mapping
    )


def test_batches_end_independently_and_ignore_padding():
    from unittest.mock import Mock

    tokenizer = Mock()
    tokenizer.apply_chat_template.side_effect = [[1, 2], [4], [5, 6]]
    rows = [{"id": str(n), "prompt": "hidden"} for n in range(3)]
    groups = full.prepare_batches(tokenizer, rows)
    assert groups == [[("0", [1, 2]), ("2", [5, 6])], [("1", [4])]]
    tokenizer.decode.return_value = "</think>Paris"
    assert full.split_answer([5, 6, 0, 9], {0, 9}, tokenizer) == {
        "answer": "Paris",
        "status": "ok",
        "tokens": 2,
    }
    tokenizer.decode.assert_called_once_with([5, 6], skip_special_tokens=False)
    assert full.split_answer([5, 6], {0, 9}, tokenizer)["status"] == "limit"


def test_resume_skips_complete_batches_and_rejects_partial_rows(tmp_path, monkeypatch):
    path = tmp_path / "baseline.jsonl"
    rows = [
        {"id": r["id"], "answer": r["gold"], "status": "ok"}
        for r in protocol.items()
        if r["split"] != "trace"
    ]
    batches = [[(r["id"], [4]) for r in rows[i : i + 20]] for i in (0, 20)]

    def generate(model, tokenizer, batch):
        assert batch == batches[1]
        return rows[20:]

    monkeypatch.setattr(full, "generate_batch", generate)
    path.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="partial batch"):
        full.evaluate(None, None, batches, path)
    path.write_text("\n".join(map(json.dumps, rows[:20])))
    assert full.evaluate(None, None, batches, path)[1] == 0
    assert len(path.read_text().splitlines()) == 40


def test_calibration_examples_do_not_leak_into_evaluation():
    items = list(protocol.items())
    saved = Path(protocol.__file__).with_name("tasks.jsonl").read_text().splitlines()
    assert items == [json.loads(line) for line in saved]
    assert Counter(i["split"] for i in items) == {"trace": 5, "math": 20, "capital": 20}
    assert len({i["prompt"] for i in items}) == len({i["id"] for i in items}) == 45
    for item in items:
        if item["split"] != "capital":
            a, b, c, m = map(int, re.findall(r"\d+", item["prompt"]))
            assert int(item["gold"]) == divmod(a * b + c, m)[1]


def test_retained_channels_are_exact_nested_and_consistent_on_ties():
    scores = np.ones((2, 10, 10), dtype=np.float32)
    scores[1, 9, 9] = 4
    previous = np.ones_like(scores, dtype=bool)
    for (rate, keep), (_, again) in zip(
        protocol.masks(scores), protocol.masks(scores), strict=True
    ):
        assert np.array_equal(keep, again)
        assert keep.sum() == round(200 * (100 - rate) / 100)
        assert keep[1, 9, 9] and not np.any(keep & ~previous)
        previous = keep


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 0])
def test_partial_or_invalid_layer_scores_are_rejected(bad):
    scores = np.ones((2, 10, 10), dtype=np.float32)
    scores[1] = bad
    with pytest.raises(ValueError):
        next(protocol.masks(scores))


def test_expert_concentration_detects_an_empty_layer():
    keep = np.zeros((2, 4, 4), dtype=bool)
    keep[1, 0] = True
    assert protocol.concentration(keep) == {
        "kept": 4,
        "live_expert_pairs": 1,
        "empty_layers": 1,
        "hhi": 1.0,
        "top_1pct_share": 1.0,
    }
    assert protocol.concentration(~np.zeros_like(keep))["hhi"] == 1 / 8


def test_missing_activation_routes_are_rejected():
    with pytest.raises(ValueError, match="routes"):
        protocol.TraceMeter().finish(512)


def test_answer_requires_eos_and_a_completed_response():
    assert pilot.final_answer("unfinished", True) == ("", "empty")
    assert pilot.final_answer("</think>Tokyo", False) == ("", "limit")
    assert pilot.final_answer("</think>\nTokyo\n", True) == ("Tokyo", "ok")


def test_model_input_excludes_gold_and_uses_fixed_template():
    from unittest.mock import Mock

    tokenizer = Mock()
    preflight.encode(tokenizer, "Test prompt")
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Test prompt"}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="low",
        return_dict=False,
    )


def test_incomplete_shard_index_is_not_ready():
    with pytest.raises(ValueError, match="tensor or shard count"):
        preflight.check_index({"weight_map": {}})


def test_report_uses_paired_answers_and_counts_truncation_as_failure(
    tmp_path, monkeypatch
):
    rows = [
        {"id": item["id"], "answer": item["gold"], "status": "ok"}
        for item in protocol.items()
        if item["split"] != "trace"
    ]
    rows[0]["answer"] = "wrong"
    (tmp_path / "baseline.jsonl").write_text("\n".join(map(json.dumps, rows)))
    rows[0]["answer"] = list(protocol.items())[5]["gold"]
    rows[1]["status"] = "limit"
    rows[20]["answer"] = "wrong"
    next(r for r in rows if r["answer"] == "Brasilia")["answer"] = "Brasília"
    shape = (2, 10, 10)
    monkeypatch.setattr(report, "SHAPE", shape)
    for cut, keep in protocol.masks(np.ones(shape)):
        path = tmp_path / f"prune-{cut}.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        np.savez(tmp_path / f"prune-{cut}.npz", keep=keep)
    assert "| 95% | 19 | 19 | 18/19 | 1/20 | 1 | 10 |" in report.table(tmp_path)
    path.write_text(json.dumps(rows[0]))
    with pytest.raises(ValueError, match="missing"):
        report.grade(path)
    path.write_text("\n".join(map(json.dumps, rows + [rows[0]])))
    with pytest.raises(ValueError, match="duplicate"):
        report.grade(path)
