from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_sumac_replay as r


def test_independent_product_crossings():
    def row(g, u):
        x, y = [torch.tensor([j]) for j in (g, u)]
        return {"act": x, "up": y, "mid": x * y}

    left = row([1, 2, 3], [4, 5, 6])
    right = row([7, 8, 9], [10, 11, 12])
    cells = dict(r.injections(left, right, (2, 0)))
    assert set(cells) == set(r.p.INTERVENE)
    assert {k: t.tolist()[0] for k, t in cells.items()} == {
        "a": [4, 10, 108],
        "b": [70, 10, 18],
        "ab": [70, 10, 108],
        "ga": [4, 10, 54],
        "ua": [4, 10, 36],
        "gb": [28, 10, 18],
        "ub": [10, 10, 18],
        "holda": [70, 88, 18],
        "holdb": [4, 88, 108],
        "holdab": [4, 88, 18],
    }


@torch.no_grad()
def test_swap_restores_all_projections_even_on_exception(tmp_path):
    layer = torch.nn.Linear
    h = SimpleNamespace(
        gate_proj=layer(4, 512, bias=False),
        up_proj=layer(4, 512, bias=False),
        down_proj=layer(512, 4, bias=False),
        act_fn=torch.nn.SiLU(),
    )
    orig = {k: w.clone() for k, w in r.matrices(h).items()}
    _, restore = r.archive(h, tmp_path, 0)
    pair = [223, 140]
    for op in r.p.ALTER:
        with pytest.raises(RuntimeError, match="interrupted"):  # noqa: SIM117
            with r.swap(h, pair, op, restore) as size:
                assert size > 0
                for k, w in r.matrices(h).items():
                    target = orig[k].clone()
                    if op in ("all", k) or (op == "inputs" and k in ("gate", "up")):
                        target[pair] = orig[k][pair[::-1]]
                    if k == "output" and op.startswith("off"):
                        target[[pair["ab".index(letter)] for letter in op[3:]]] = 0
                    assert w.equal(target)
                raise RuntimeError("interrupted")
        assert all(w.equal(orig[k]) for k, w in r.matrices(h).items())
