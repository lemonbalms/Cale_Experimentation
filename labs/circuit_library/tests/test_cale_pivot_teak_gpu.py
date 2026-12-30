"""Small independent checks of matrix changes, inputs, and reciprocal signs."""

import pytest

torch = pytest.importorskip("torch")
s = pytest.importorskip("experiments.cale.pivot_teak_gpu")
e = s.edges


def test_whole_and_contrast_ablation_leave_other_columns_untouched():
    W = torch.arange(1, 25, dtype=torch.bfloat16).view(4, 6)
    saved = W.clone()
    u = torch.eye(4, dtype=torch.float64)[0]
    ids = [1, 3]
    for mode in s.p.EDITS:
        out, stats = e.edits(W, u, ids, mode)
        assert W.equal(saved) and stats["remaining"] == 0
        for mat in out.values():
            assert e.restore(W, mat, ids).equal(W)
        assert out["edit"][0, ids].count_nonzero() == 0
        assert out["edit"][1:, ids].equal(W[1:, ids]) == (mode == "axis")
        a, b, c = stats["gram"][0]
        assert a == stats["gram"][1][1] == stats["gram"][2][2] and b == c == 0


def test_ordered_operand_edges_recover_exact_endpoints():
    def ref(a, b):
        g = torch.tensor([a])
        up = torch.tensor([b])
        return {"act": g, "up": up, "mid": g * up}

    a, b = ref([2, 4, 6], [1, 3, 5]), ref([7, 8, 9], [2, 1, 5])
    v = e.products(a, b, [0, 2])
    assert v["only"].tolist() == [[14, 12, 45]]
    assert v["except"].tolist() == [[2, 8, 30]]
    assert v["act"].tolist() == [[7, 12, 45]] and v["up"].tolist() == [[4, 12, 30]]


def test_screen_uses_both_directions_and_gate():
    ref = {
        "gate": torch.zeros(4, 1),
        "mid": torch.tensor([[1, 2], [4, 1], [3, 7], [2, 5]]),
    }
    reader = torch.tensor([1.0, 0.0], dtype=torch.float64)
    W = torch.tensor([[2.0, 3.0], [3.0, -1.0]])
    assert s.rank(ref, reader, W, torch.tensor([34, 32, 32, 34])) == [8.0, 3.0]


def test_worker_barrier_rejects_different_column_norms(tmp_path, monkeypatch):
    monkeypatch.setattr(s.p, "spec", lambda: {"plan": 1})
    s.full.dump(tmp_path / "selection-0.json", [0, s.p.spec(), [0] * 512, [2] * 512])
    with pytest.raises(ValueError, match="screen identity"):
        s.freeze(tmp_path, 1, [0] * 512, [1] * 512)


def test_exact_native_endpoint_and_cuts_on_a_small_shared_expert():
    g = torch.Generator().manual_seed(1234)
    expert = torch.nn.Module()

    def dense(n, m):
        layer = torch.nn.Linear(n, m, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            layer.weight.copy_(torch.randn((m, n), generator=g) * 0.1)
        return layer

    expert.gate_proj = dense(12, 8)
    expert.up_proj = dense(12, 8)
    expert.act_fn = torch.nn.SiLU()
    expert.down_proj = dense(8, 2048)
    reader = torch.eye(1, 2048, dtype=torch.float64)[0]
    saved = expert.down_proj.weight.detach().clone()

    def random(n):
        return torch.randn((64, n), generator=g, dtype=torch.bfloat16)

    with torch.inference_mode():
        x = random(12)
        host = {
            "feature": x,
            "act": expert.act_fn(expert.gate_proj(x.repeat(64, 1)))[:64],
            "up": expert.up_proj(x.repeat(64, 1))[:64],
            "routed": random(2048),
            "gate": random(1),
            "mlp_gain": random(4),
        }
        host["mid"] = host["act"] * host["up"]
        other = {key: s.peer(value) for key, value in host.items()}
        trial = e.Interventions(expert, reader, {"one": [0]})
        trial.inputs(expert, host)
        z = random(8192)
        result = trial.evaluate(other, host, z, host, lambda h: h[:, :16].clone())
        shared = expert.down_proj(host["mid"].repeat(64, 1))[:64]
        full = z + s.palm.write(host["routed"], shared, host["gate"], host["mlp_gain"])
        assert result["scores"]["end"].equal(full[:, :16])
        assert len(result["controls"]) == 7 and len(result["weights"]) == 6
        assert expert.down_proj.weight.equal(saved)
