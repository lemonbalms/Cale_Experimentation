"""Control paired identities, omission tests, precision, routing and portable storage."""

import json
import re

import numpy as np
import pytest

from experiments.cale import lab_adapt, lab_report
from experiments.cale import lab_plan as plan


def test_five_balanced_test_domains_and_disjoint_prompts():
    rows = plan.generate()
    assert rows == plan.generate()
    assert len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == 1150
    for g in plan.DOMAINS:
        for p, n in (("practice", 10), ("dev", 20), ("test", 200)):
            part = [r for r in rows if r["group"] == g and r["panel"] == p]
            assert len(part) == n
            assert all(len(set(r["options"])) == 4 for r in part)
            if p == "test":
                assert np.bincount([r["gold"] for r in part]).tolist() == [50] * 4


def test_answers_recompute_independently_of_option_order():
    cities = dict(plan.PLACES)
    reverse = {b: a for a, b in cities.items()}
    for r in plan.generate():
        q, g = r["question"], r["group"]
        digits = list(map(int, re.findall(r"\d+", q)))
        if g == "capital":
            if r["family"] == "forward":
                expected = cities[q.split("of ")[1][:-1]]
            else:
                expected = reverse[q.split("has ")[1].split(" as its")[0]]
        elif g == "math":
            a, b, c, *d = digits
            expected = str((a * b + c) % d[0] if d else a + b - c)
        elif g == "sort":
            expected = ", ".join(str(x) for x in sorted(digits))
        elif g == "logic":
            relations = dict(re.findall(r"(\w+) is taller than (\w+)", q))
            first = next(iter(set(relations) - set(relations.values())))
            order = [first]
            for _ in range(3):
                order.append(relations[order[-1]])
            expected = order[
                ["tallest", "second tallest", "second shortest", "shortest"].index(
                    r["family"]
                )
            ]
        else:
            vals = digits[:5]
            expected = str(
                vals[5 - digits[-1] if r["family"] == "index" else 4 - digits[-1]]
            )
        assert expected == r["options"][r["gold"]]


def test_control_equalizes_channels_for_each_expert_and_preserves_core():
    parent = np.ones((2, 3, 24), bool)
    parent[0, 1, 4:] = False
    core = parent.copy()
    core[:, :, 5:] = False
    e = np.arange(parent.size, dtype=np.float32).reshape(parent.shape)
    task = lab_adapt.specialist(e, parent, core)
    control = core | plan.scramble(task & ~core, parent & ~core, 10)
    assert not (task & ~parent).any() and not (core & ~task).any()
    assert not (control & ~parent).any()
    assert np.array_equal(task.sum(-1), control.sum(-1))
    with pytest.raises(ValueError):
        lab_adapt.specialist(np.zeros_like(e), parent, core)


def test_router_and_gate_ignore_answer_keys_and_panel_test_performance():
    data = plan.generate()
    sample = data[:50] + data[50:52]
    routes = lab_adapt.routing(sample)
    for r in sample:
        r.update(gold=0, options=["unknown"] * 4)
    assert routes == lab_adapt.routing(sample)
    base = {r["id"]: r["gold"] for r in data}
    records = {g: base.copy() for g in (*plan.DOMAINS, "packed")}
    records["math"]["dev-math-000"] = (base["dev-math-000"] + 1) % 4
    assert lab_report.choose(data, records)["math"] == "math"
    records["math"]["dev-math-001"] = (base["dev-math-001"] + 1) % 4
    assert lab_report.choose(data, records)["math"] == "packed"
    for r in data:
        if r["panel"] == "test":
            del r["gold"]
    assert lab_report.choose(data, records)["math"] == "packed"


def test_reject_unpaired_and_cluster_paired_capitals():
    rows = [
        {"id": f"test-capital-{i:03}", "group": "capital", "gold": 1} for i in range(4)
    ]
    a = {r["id"]: 1 for r in rows}
    b = {r["id"]: i % 2 for i, r in enumerate(rows)}
    stats = lab_report.compare(rows, a, b)
    assert stats["lost"] == 2 and stats["interval95_pp"] == [-50, -50]
    with pytest.raises(ValueError):
        lab_report.report(rows, {"bad": {}})


def test_unknown_questions_return_to_parent():
    train = {g: [plan.features(g)] for g in plan.DOMAINS}
    assert plan.classify("???", train) == "packed"


def backend():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from experiments.cale import lab_quant, lab_runtime

    return torch, lab_quant, lab_runtime


def test_sample_endpoints_are_exact_above_float32_resolution():
    _, q, _ = backend()
    sample = q.sample_ids(160003584)
    assert int(sample[-1]) == 160003583 and int(sample[0]) == 0


def test_zero_rows_and_mixed_precision_reconstruction(tmp_path):
    torch, q, _ = backend()
    v = torch.randn((12, 64), generator=torch.Generator().manual_seed(393)).bfloat16()
    v[0] = 0
    raw = {"index": torch.arange(12, dtype=torch.int32), "up": v, "down": v, "gate": v}
    for mask in (
        torch.zeros(12, dtype=torch.bool),
        torch.ones(12, dtype=torch.bool),
        torch.arange(12) % 2 == 1,
    ):
        rec = q.decode(q.encode(raw, mask))
        for k in ("up", "down", "gate"):
            assert torch.equal(rec[k][mask], v[mask])
            assert torch.isfinite(rec[k]).all()
            assert not rec[k][0].count_nonzero()
            assert (rec[k].float() - v.float()).abs().max() < 0.04
    (tmp_path / "lookup.json").write_text(json.dumps({"shape": [12, 64]}))
    (tmp_path / "lookup.i8").write_bytes(b"")
    with pytest.raises(ValueError):
        q.Table(tmp_path)


def test_independent_reader_reconstructs_only_present_rows():
    torch, q, runtime = backend()
    x = torch.arange(4 * 2048).view(4, 2048).bfloat16() / 2000
    raw = {
        "index": torch.tensor([0, 2, 3, 7], dtype=torch.int32),
        "gate": x,
        "up": x,
        "down": x,
    }
    encoded = q.encode(raw, torch.tensor([True, False, False, True]))
    masks = torch.zeros(6, 2, 4, dtype=torch.bool)
    masks[0].view(-1)[raw["index"].long()] = True
    for stream in (True, False):
        expert = runtime.Experts(encoded, masks, stream)
        dense = expert.project("gate", expert.lookup)
        assert torch.equal(dense[masks[0]], q.decode(encoded)["gate"])
        assert not dense[~masks[0]].count_nonzero()


def test_manifest_does_not_follow_outside_paths(tmp_path):
    _, _, runtime = backend()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": "mixed-circuits-v1", "files": {"../x": "0"}})
    )
    with pytest.raises(ValueError):
        runtime.verify(tmp_path)


def test_no_keys_in_portable_challenge_and_generalization_probes():
    backend()
    from experiments.cale import lab_export

    rows = lab_export.challenge(plan.generate())
    assert len(rows) == 1010 and all(
        set(r) <= {"options", "question", "id"} for r in rows
    )
    assert sum("options" not in r for r in rows) == 10


def test_dynamic_mask_follows_original_request_after_sorting():
    torch, _, _ = backend()
    pytest.importorskip("transformers")
    from experiments.cale.lab_stream import Experts

    seed = torch.Generator().manual_seed(121)
    h = 16
    x = torch.randn(12, h, generator=seed).bfloat16()
    index = torch.tensor([[0, 3], [1, 2], [2, 3], [3, 1]] * 3)
    weights = torch.tensor([[0.5, 0.5]] * len(index))
    gu = torch.randn((256, 16, h), generator=seed).bfloat16()
    down = torch.randn((256, h, 8), generator=seed).bfloat16()
    module = Experts(gu, down)
    masks = torch.rand((3, 256, 8), generator=seed) > 0.5
    module.length = 4
    module.mask = masks
    both = module(x, index, weights)
    for j, mask in enumerate(masks):
        module.mask = mask
        direct = module(x, index, weights)
        assert torch.equal(direct[j * 4 : j * 4 + 4], both[j * 4 : j * 4 + 4])


def test_item_archive_rejects_incomplete_and_invalid_labels():
    from experiments.cale import lab_verify

    rows = [{"id": "test-capital-010"}]
    for text in ("", "Z", "AB"):
        with pytest.raises(ValueError):
            lab_verify.unpack_predictions({"candidate": text}, rows)
    assert (
        lab_verify.unpack_predictions({"candidate": "B"}, rows)["candidate"][
            "test-capital-010"
        ]
        == 1
    )


def test_split_and_combined_reader_obey_the_same_route(monkeypatch):
    torch, _, runtime = backend()
    pytest.importorskip("transformers")
    from transformers.integrations import moe

    # This kernel uses an integer histogram on CUDA. CPU histc only accepts floats.
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda x, **kw: histc(x.float(), **kw))
    widths = []

    def dense(x, w, ends):
        widths.append(w.shape[1])
        return torch.cat(
            [
                x[a:b] @ wk.T
                for a, b, wk in zip(
                    [0] + ends[: len(w)].tolist()[:-1],
                    ends[: len(w)].tolist(),
                    w,
                    strict=True,
                )
            ]
        )

    monkeypatch.setattr(moe, "_grouped_linear", dense)
    index = torch.tensor([[1], [0]])
    weights = torch.ones(2, 1)
    x = torch.ones(2, 3)
    y = torch.arange(1, 13, dtype=torch.float32).view(2, 2, 3) / 8
    masks = torch.zeros((2, 256, 2), dtype=torch.bool)
    masks[0, :2] = True
    masks[1, :2] = torch.eye(2, dtype=torch.bool)
    values = []
    for split in [False, True]:
        m = runtime.Experts(
            {"index": torch.arange(4), "high": torch.ones(4, dtype=torch.bool)},
            masks,
            False,
            split,
        )
        m.active = [1, 0]
        m.project = lambda key, ids: y
        values.append(m(x, index, weights))
    assert widths == [4, 3, 2, 2, 3]
    assert torch.equal(values[0], values[1])
    expected = torch.nn.functional.silu(y[1, 1].sum()) * y[1, 1].sum() * y[1, 1]
    torch.testing.assert_close(values[0][0], expected)


def test_reader_audit_requires_shard_and_rejects_external_weights(tmp_path):
    from experiments.cale import lab_verify

    log = tmp_path / "aligned-open.log"
    log.write_text("config.json")
    with pytest.raises(ValueError):
        lab_verify.check_read(tmp_path, log.name)
    log.write_text("experts-39.safetensors")
    assert lab_verify.check_read(tmp_path, log.name)
    log.write_text("experts-39.safetensors\nphysical-5/input")
    with pytest.raises(ValueError):
        lab_verify.check_read(tmp_path, log.name)
