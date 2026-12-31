"""Reconstruct every strict loss and its recovery without invoking the case scorer."""

import json
from collections import Counter

import numpy as np
import pytest

from experiments.cale import pivot_rooibos as p


def strict(v, answer):
    return v[4] == answer and v[6] > v[7]


def compare(items, record, samples):
    base = {i for i, (hit, _) in items.items() if hit}
    losses = {i: [] for i in base}
    by_layer = {"35": ("u1", "putinput"), "36": ("u31", "putcarry"), "37": ("p7", "p")}
    for layer, (arm, start) in by_layer.items():
        result = record["layers"][layer]

        def winners(state):
            return {i for i, (_, s) in items.items() if s[state]}

        lost = base - winners(arm)
        primary = winners(start + "23")
        control = winners(start + "14")
        for i in lost:
            losses[i].append(layer)
        assert result["totals"] == {
            "inputs": len(items),
            "wins": len(base),
            "losses": len(lost),
        }
        assert len({i[0] for i in lost}) == result["stems"]["any_loss"]
        assert result["overlap"] == len(lost & primary & control)
        a, b = len(lost & primary), len(lost & control)
        assert result["gains"] == {"14": a, "23": b}
        for k, after in [("14", primary), ("23", control), ("changed", winners(arm))]:
            v = result["transitions"][k]
            assert v["regained"] == len(lost & after) and v["new_gain"] == len(
                after - base
            )
            assert v["new_loss"] == len((base - lost) - after) and v["wins"] == len(
                after
            )
        assert result["pass"] == (
            len(lost) >= 10 and a >= len(lost) / 2 and a > b and base - lost <= primary
        )

        def counts(selected):
            indices = [i[0] for i in selected]
            return samples @ np.bincount(indices, minlength=samples.shape[1])

        denominator = counts(lost)
        keep = denominator > 0
        x, y = counts(primary & lost), counts(control & lost)
        for k, nums in (("14", x), ("23", y), ("difference", x - y)):
            r = result["rates"][k]
            assert r["draws"] == int(keep.sum())
            if r["draws"]:
                assert np.allclose(
                    r["ci"],
                    np.percentile(nums[keep] / denominator[keep], [2.5, 97.5]),
                    rtol=0,
                    atol=1e-12,
                )
            else:
                assert r["ci"] is None
    assert record["loss_sets"] == dict(
        Counter("+".join(sorted(v, reverse=True)) for v in losses.values() if v)
    )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-621/cases.json").exists(),
    reason="requires private recovery data",
)
def test_held_out_loss_intersections_and_clustered_recovery_rates():
    cases = json.loads((p.ROOT / "pivot-621/cases.json").read_bytes())
    rows = {key: {} for key in ("change", "same", "absent")}
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-621/trace-{j}.json").read_bytes())
        for i, batch in enumerate(raw["rows"]):
            ctx = ("change", "same", "absent")[i // 4 % 3]
            arm = batch["arms"]["axis"]["scores"]
            for z, b in enumerate(batch["baseline"]):
                index = 96 * (i // 12) + 3 * (z // 2) + j
                letter = p.words(i)[index % 96][z % 2][5 * (i % 2)]
                target = ord(letter) - 33
                rows[ctx][(index, i % 4, z % 2)] = (
                    strict(b, target),
                    {k: strict(arm[k][z], target) for k in arm},
                )
    rng = np.random.default_rng(778621)
    samples = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(4)]
    )
    for ctx, items in rows.items():
        assert len(items) == 3072
        for k, a, b in [("1", 0, 192), ("2", 192, 384), ("all", 0, 384)]:
            part = {(n - a, w, z): v for (n, w, z), v in items.items() if a <= n < b}
            compare(part, cases[ctx][k], samples[:, a:b])
        for layer in ("35", "36", "37"):
            assert cases[ctx]["replicated"][layer] == all(
                cases[ctx][panel]["layers"][layer]["pass"] for panel in ("1", "2")
            )
