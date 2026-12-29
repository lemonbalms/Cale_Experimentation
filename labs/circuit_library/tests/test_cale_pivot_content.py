import pytest

from experiments.cale import pivot_content as p


def test_new_content_questions_and_realignment():
    prior = {frozenset(w) for group in p.PAST for w in group}
    study = p.Study()
    words = {frozenset(w) for group in study.panels() for w in group}
    assert len(words) == 192 and not words.intersection(prior)
    assert len(study.metadata(0)["words"]) == 128 and study.GROUPS == ("298", "299")
    assert study.key == "parts"


@pytest.mark.parametrize("linear", [True, False])
def test_layer_recombination_preserves_original_endpoints_and_query(linear):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_content_gpu as g

    class Attention(torch.nn.Module):
        layer_type = "linear_attention" if linear else "full_attention"
        key_dim = 1
        value_dim = 2

        def __init__(self):
            super().__init__()
            self.in_proj_qkv = torch.nn.Linear(4, 4, bias=False)
            self.v_proj = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.in_proj_qkv.weight.copy_(torch.eye(4))
                self.v_proj.weight.copy_(torch.eye(4)[2:])

        def forward(self, x):
            values = (
                self.in_proj_qkv(x)
                if linear
                else torch.cat([x[:, :, :2], self.v_proj(x)], -1)
            )
            return values.cumsum(1)

    op = Attention()
    z = torch.zeros(32, 2, 18, 4)
    z[g.PAIR, :, -3] = torch.tensor([1, 2, 3, 4])
    z[g.PAIR, :, -2] = torch.tensor([5, 6, 7, 8])
    for row in g.r.ROWS:
        z[row] = z[g.PAIR].clone()
    h = z.flatten(0, 1)
    x = g.r.substitute(h, 2)
    y = g.projected(op, (h,), {}, x, linear, g.MIXED)
    for cell in p.p.CELLS:
        _, a, b, m = map(int, cell)
        expected = torch.tensor([b, 2 * b, 3 * a, 4 * a]) + m * torch.tensor(
            [5, 6, 7, 8]
        )
        assert (g.pack(y)[g.I[cell], :, -1] == expected).all()
    assert not op.v_proj._forward_hooks and not op.in_proj_qkv._forward_hooks
    original = g.pack(op(h))
    assert original[g.PAIR, 0, -1].tolist() == [6, 8, 10, 12]
    audit = {}
    g.probe(op, (h,), {}, original, linear, 32 if linear else 35, audit)
    assert torch.allclose(
        torch.tensor(audit["projections"][0][1:])[:, 0],
        torch.tensor([5.0, 5.0**0.5, 5.0, 5.0**0.5]),
    )


def test_both_projection_components_are_read_at_the_first_late_layer():
    pytest.importorskip("torch")
    from experiments.cale import pivot_route_gpu as g

    study = p.Study()
    assert len(set(g.equivalences(study, 31))) == 2
    assert len(set(g.equivalences(study, 32))) == 16


@pytest.mark.parametrize("n", [63, 64])
def test_index_coverage_requires_all_distinct_positions_at_each_final_query(n):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_content_gpu as g

    indices = torch.full((64, n, n + 4), -1, dtype=torch.int32)
    indices[:, -1, :n] = torch.arange(n).flip(0)
    g.check_index(indices, n)
    g.check_index(indices.unsqueeze(1), n)
    for invalid in (-1, 0, n + 1):
        indices[63, -1, 1] = invalid
        with pytest.raises(ValueError, match="incomplete key set"):
            g.check_index(indices, n)
