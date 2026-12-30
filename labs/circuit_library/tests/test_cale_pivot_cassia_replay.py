import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cassia_replay as r


def test_swap_isolates_one_operand_and_locates_same_answer_donor():
    def row(a, b):
        return {
            "act": torch.full((2, 512), a),
            "up": torch.tensor([b, b + 1])[:, None].expand(2, 512),
        }

    host = row(2, 3)
    donor = row(5, 7)
    assert r.swap(host, donor, "gate").tolist() == [15, 20]
    assert r.swap(host, donor, "up").tolist() == [14, 16]
    assert r.swap(host, donor, "up", True).tolist() == [16, 14]
    assert r.swap(host, donor, "both").tolist() == [35, 40]
    assert not r.swap(host, donor, "cut").any()


def test_equal_norm_peer_outputs_keep_sign():
    x = torch.zeros(64, 8, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 0] = 2
    w = torch.zeros((8, 512))
    w[3, 386] = 2
    w[7, 119] = 3
    arms, gram = r.controls(x, y, w, -torch.ones(64))
    assert arms[0].equal(y) and arms[1].equal(-arms[2])
    assert (arms[3][:, 3] == -2).all() and (arms[4][:, 7] == -2).all()
    assert all(g[k][k] == 128 for g in gram for k in range(5))


def test_held_back_edge_uses_reverse_recipient_for_same_class():
    def data(s):
        return {
            "paths": {"A": {"up": [list(range(j + s, j + s + 64)) for j in range(4)]}}
        }

    peer = {"up": torch.arange(64)[:, None].expand(64, 512)}
    a, b, c = r.offsets(data(0), data(5), peer, "A", torch.zeros(64))
    assert a[:, 0].tolist() == [0, 1, 2, 3]
    assert b[:, 0].tolist() == [5, 6, 7, 9] and c[:, 0].tolist() == [0, 0, 0, 1]
