import json
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import geometry, heldout, paired, paired_audit, protocol


def test_parallel_and_opposite_channels_get_little_new_energy():
    torch = pytest.importorskip("torch")
    x = torch.tensor(
        [[[1.0, -2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]
    )
    new = geometry.novelty(x, torch.tensor([[2.0, 3.0, 1.0, 0.0]]))
    assert new[0].tolist() == pytest.approx([0.0, 1.0, 1.0, 0.0], abs=3e-5)


def test_direction_residual_excludes_the_entire_earlier_span():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]])
    new = geometry.novelty(x, torch.tensor([[3.0, 2.0, 1.0]]))
    assert new[0, 2].item() == pytest.approx(1 / 3, abs=2e-5)


def test_all_methods_keep_identical_budgets_and_nested_subsets():
    rng = np.random.default_rng(33)
    z = rng.uniform(0.01, 1, (2, 5, 40))
    r = rng.uniform(0, 1, z.shape)
    previous = {}
    for cut, name, keep in geometry.masks(z, r):
        if name == "activation":
            counts = keep.sum(axis=-1)
        assert keep.sum() == round(z.size * (1 - cut / 100))
        assert np.array_equal(keep.sum(axis=-1), counts)
        if name in previous:
            assert not np.any(keep & ~previous[name])
        previous[name] = keep
    assert len(previous) == 5
    assert not np.array_equal(previous["geometry"], previous["activation"])
    with pytest.raises(ValueError):
        next(geometry.masks(z, r * 3))


def test_geometry_favors_a_weaker_independent_channel():
    scores = np.array([[[4.0, 3.0, 2.0, 1.0]]])
    residual = np.array([[[1.0, 0.0, 1.0, 1.0]]])
    rows = list(geometry.masks(scores, residual, (50,)))
    assert rows[0][2].ravel().tolist() == [True, True, False, False]
    assert rows[1][2].ravel().tolist() == [True, False, True, False]


def test_no_reused_prompts_or_position_bias():
    rows = list(heldout.tasks())
    old = {t["prompt"].split("?")[0] for t in protocol.items()}
    new = {t["prompt"].split("?")[0] for t in rows}
    assert len(new) == len(rows) == 40 and not new.intersection(old)
    for t in rows:
        if t["split"] == "math":
            a, b, c, m = map(int, re.findall(r"\d+", t["prompt"]))
            assert int(t["gold"]) == divmod(a * b + c, m)[1]
        assert len(set(t["options"])) == 4
        assert heldout.choice(t, 0)[1] != heldout.choice(t, 1)[1]
    for split in ("math", "capital"):
        for rot in (0, 1):
            counts = Counter(
                heldout.choice(t, rot)[1] for t in rows if t["split"] == split
            )
            assert counts == {k: 5 for k in range(4)}
    jobs = list(heldout.jobs())
    assert len(jobs) == len(set(jobs)) == 31
    assert sum(g for _, _, g in jobs) == 21
    assert all(c == 65 and g for _, c, g in jobs[1:6])


def test_free_scoring_rejects_conflicts_cutoffs_and_incidental_digits():
    math, *_ = heldout.tasks()
    capital = list(heldout.tasks())[20]

    def score(text, row=math, status="ok"):
        return heldout.grade({"answer": text, "status": status}, row)

    assert score("9") == (True, True)
    assert score("**Answer: 9**") == (False, True)
    assert score(r"$\boxed{9}$") == (False, True)
    assert score("9", status="limit") == (False, False)
    assert not score("9\nAnswer: 7")[1]
    assert not score("The values 9 and 6 might work.")[1]
    assert score("The capital of China is **Beijing**.", capital) == (False, True)
    assert score("Beijing or Paris", capital) == (False, False)


def test_choice_uses_last_real_token_of_each_row():
    torch = pytest.importorskip("torch")

    class Toy:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.empty(0))

        def __call__(
            self, input_ids, attention_mask, use_cache, logits_to_keep, return_dict
        ):
            logits = torch.nn.functional.one_hot(input_ids, 5).float()
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    batch = [("a", [3, 1]), ("b", [4, 3, 2]), ("c", [3, 2, 1, 4])]
    rows = paired.choice_batch(Toy(), 1, [1, 2, 3, 4], batch)
    assert [np.argmax(r["logits"]) for r in rows] == [0, 1, 3]


def test_paired_check_maps_rotated_answers_and_rejects_duplicate_ids(tmp_path):
    task = next(heldout.tasks())
    key = task["id"]
    answers = []
    for rotation in (0, 1):
        logits = [0.0] * 4
        logits[heldout.choice(task, rotation)[1]] = 3.0
        answers.append({"id": key, "rotation": rotation, "logits": logits})
    path = tmp_path / "choice.json"
    path.write_text(json.dumps(answers))
    (tmp_path / "free-0.json").write_text(
        json.dumps([{"id": key, "status": "limit", "answer": "", "tokens": 512}])
    )
    (tmp_path / "free-1.json").write_text("[]")
    a = paired_audit.score(tmp_path, [task], True)
    assert a[key]["both"] and a[key]["stable"]
    assert not a[key]["content"] and a[key]["limit"]
    assert a[key]["limit_but_both"]
    answers[1]["logits"] = [3.0] * 4
    path.write_text(json.dumps(answers))
    b = paired_audit.score(tmp_path, [task], True)
    assert b[key]["ties"] == 1 and b[key]["correct_orders"] == 1
    assert not b[key]["limit_but_both"]
    assert paired_audit.contrast(a, b, [key], "both") == {"gains": [key], "losses": []}
    path.write_text(json.dumps(answers + [answers[1]]))
    with pytest.raises(ValueError, match="duplicate"):
        paired_audit.score(tmp_path, [task], True)


def test_overlap_counts_only_within_each_expert(tmp_path):
    (tmp_path / "masks").mkdir()
    mask = np.array([[[True, True], [True, False], [False, False]]])
    np.save(geometry.mask_path(tmp_path, 50, "activation"), mask)
    assert paired_audit.overlap_info(tmp_path, 50) == {
        "full_experts": 1,
        "full_share": 2 / 3,
        "expected_random_overlap": 5 / 6,
    }
