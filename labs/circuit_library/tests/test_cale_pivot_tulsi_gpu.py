import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_tulsi_gpu as g


def test_project_uses_native_origin_after_subtracting_two_weight_edited_endpoints():
    x = torch.tensor([[1.0, 3.0, 0.0, 0.0]]).bfloat16()
    src = x + 2
    donor = src + torch.tensor([[2.0, 4.0, 0.0, 0.0]]).bfloat16()
    v = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    z, alpha = g.project(x, src, donor, v)
    assert alpha.item() == 2 and z.tolist() == [[3.0, 3.0, 0.0, 0.0]]


def test_written_sum_is_bf16_and_masks_are_reversible():
    gen = torch.Generator().manual_seed(220)

    def operands():
        return {
            k: torch.randn(2, h, generator=gen).bfloat16()
            for k, h in zip(
                ("input", "attention", "routed", "shared", "gain"),
                [8, 8, 2, 2, 4],
                strict=True,
            )
        }

    x, y = operands(), operands()
    for k in range(32):
        a = g.producers.combine(x, y, k)
        assert a.equal(g.producers.combine(y, x, 31 - k))
        first = (y if k & 1 else x)["input"] + (y if k & 2 else x)["attention"]
        write = (y if k & 4 else x)["routed"] + (y if k & 8 else x)["shared"]
        gain = (y if k & 16 else x)["gain"]
        assert a.equal(first + (write[:, None] * gain[:, :, None]).flatten(1))


def test_serial_stream_restoration_keeps_other_products():
    x = torch.arange(16.0).view(1, 1, 4, 4)
    y = x + torch.tensor([1, 2, 4, 8]).view(1, 1, 4, 1)
    z = g.cross(x, y)
    base = x.mean(2)[:, 0]
    assert (z["14"] - base == 2.25).all() and (z["23"] - base == 1.5).all()
    assert z["14"].equal(g.cross(y, x)["23"])


def test_shared_projection_replays_actual_input_and_has_independent_reference():
    from types import SimpleNamespace

    w = torch.nn.Linear(3, 7, bias=False)
    inputs = torch.randn(64, 3)
    output = g.prev.f.old.project(w, inputs)
    layer = SimpleNamespace(
        mlp=SimpleNamespace(shared_expert=SimpleNamespace(down_proj=w))
    )
    t = {
        "op_inputs": {
            "shared": inputs,
            "shared_output": output,
            "gate": torch.zeros(64, 1),
        }
    }
    x, z, ref = g.producers.evaluate(layer, t, "shared")
    assert ref.equal(output) and x.equal(ref) and z.equal(ref * 0.5)
