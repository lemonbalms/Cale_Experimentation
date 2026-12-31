"""Re-evaluate every directional test from raw prompt order, including all ties."""

import json
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_crossroads as p

verify_sign = runpy.run_path(
    str(Path(__file__).with_name("test_cale_pivot_neighbor_audit.py"))
)["verify_sign"]


def verify_tests(energy, loss, record):
    checked = set()

    def verify(k, v):
        assert k not in checked
        verify_sign(v, record[k])
        checked.add(k)

    verify("specific", energy["late.source"] - energy["markers.source"])
    verify("weight7", loss["weight7"])
    for h in (6, 15):
        verify(f"weight7-{h}", loss["weight7"] - loss[f"weight{h}"])
    for s in ("late.", "markers."):
        a = {k[len(s) :]: v for k, v in energy.items() if k.startswith(s)}

        def larger(name, x, y=0, s=s):
            verify(s + name, x - y)

        l = a["source"]
        full = a["early"]
        b = a["early38"]
        larger("source", l)
        larger("only", 2 * full, l)
        larger("block", l, 2 * a["earlyOff"])
        larger("onlyMore", full, a["earlyOff"])
        larger("read", 2 * a["source38"], l)
        larger("readBlock", l, 2 * a["sourceStop"])
        larger("send", 2 * b, full)
        larger("interrupt", full, 2 * a["earlyStop"])
        larger("sendMore", b, a["earlyStop"])
        larger("over37", b, a["early37"])
        larger("overOther", b, a["other38"])
        larger("overFinal", b, a["final38"])
        larger("overEarlier", full, a["final"])
        larger("overFull", 2 * b, l)
        for k, alt in (("rest", "line"), ("line", "rest")):
            larger(k + ".half", 2 * a[k], full)
            larger(k + ".subset", a[k], a[alt])
            larger(k + ".control", a[k], a[k + "Ctrl"])
        for h in range(8):
            larger(f"h{h}.loss", full, a[f"omit{h}"])
            larger(
                f"h{h}.matched", full + a[f"omit{8 + h}"], a["other"] + a[f"omit{h}"]
            )
        for k, alt in (("all", "allOff"), ("allOff", "all")):
            larger(k + ".over", 2 * a[k], l)
            larger(k + ".under", l, 2 * a[alt])
            larger(k + ".more", a[k], a[alt])
        for k in ("source", "early", "allOff"):
            larger(k + "38.positive", a[k])
            larger(k + "38.over", 2 * a[k + "38"], a[k])
            larger(k + "38.under", a[k], 2 * a[k + "Stop"])
            larger(k + "38.more", a[k + "38"], a[k + "Stop"])
            larger(k + "Att.under", a[k], 2 * a[k + "Att"])
            larger(k + "Mlp.under", a[k], 2 * a[k + "Mlp"])
            larger(k + "Att.stronger", a[k + "Mlp"], a[k + "Att"])
            larger(k + "Mlp.stronger", a[k + "Att"], a[k + "Mlp"])
    assert set(record) == checked and len(checked) == 136


def fixed(y, k):
    # arm x wording x channel. For a fixed rival use the recipient's
    # column on the donor side as well, even when original IDs differ.
    e = np.zeros(len(y))
    loss = np.zeros(len(y))
    den = 0
    for w in (0, 1):
        ix = k if k != 9 else 9 + w
        ref = y[0, 1 - w, 0] - y[0, 1 - w, ix]
        v = y[:, w, 0] - y[:, w, ix]
        den += (v[0] - ref) ** 2
        e -= (v - ref) ** 2
        loss += v[0] - v
    return den, den + e, loss


def test_same_recipient_on_both_sides():
    y = np.zeros((2, 2, 11))
    y[..., 0] = [8, 10]
    y[0, :, 9:] = [[7, 4], [5, 9]]
    y[1, :, 9:] = [[3, 4], [5, 6]]
    den, e, loss = fixed(y, 9)
    assert den == 25 and e.tolist() == [0, 25] and loss.tolist() == [0, -7]


def recount(root):
    out = json.loads((root / "pivot-crossroads.json").read_bytes())
    arms = out["arms"]
    n = len(arms)
    assert tuple(arms) == p.ARMS
    energies = np.zeros((2, 3, n, 192))
    loss = np.zeros_like(energies)
    den = np.zeros((2, 3))
    totals = np.zeros((2, n, 5), dtype=int)
    flips = np.zeros((2, n, 192, 2, 2, 2), dtype=bool)
    examples = [{}, {}]
    for j in range(3):
        rows = json.loads((root / f"pivot-713/chain-{j}.json").read_bytes())["rows"]
        for ctx, b, c, q in np.ndindex(2, 2, 2, 2):
            i = 16 * ctx + 8 * b + 4 * c + q
            v = np.stack([np.array(rows[m]["scores"]) for m in (i, i + 2)], axis=2)
            for col in range(64):
                y = v[:, col]
                w = col % 2
                stem = 96 * b + j + 3 * (col // 2)
                label = rows[i]["ids"][col][0]
                tied = y[..., 5] == y[..., 6]
                ok = (y[..., 3] == label) & ~tied
                for idx, bit in enumerate((ok, ok & ~ok[0], ~ok & ok[0], tied)):
                    totals[ctx, :, idx] += bit.sum(1)
                flip = (ok[0].sum() == 1) & (ok != ok[0]).all(1)
                flags = (
                    (y[..., 3] == y[0, ::-1, 3]).all(1) & ~tied.any(1) & ~tied[0].any()
                )
                totals[ctx, :, 4] += flip & flags
                flips[ctx, :, stem, c, q, w] = flip
                for s in ("late", "markers"):
                    if flip[arms.index(s + ".source")]:
                        word = p.Panel(ctx).words(p.ROWS[i][1])[stem % 96][w]
                        examples[ctx][(s, stem, c, q, w)] = (
                            word,
                            ok.tolist(),
                            y[..., 3].astype(int).tolist(),
                            tied.tolist(),
                        )
                for m, k in enumerate((1, 2, 9)):
                    d, e, l = fixed(y, k)
                    den[ctx, m] += d
                    energies[ctx, m, :, stem] += e
                    loss[ctx, m, :, stem] += l
    for ctx, rec in enumerate(out["contexts"]):
        obs = {
            (c["source"], *c["indices"]): (
                c["letters"],
                c["wins"],
                c["winners"],
                c["ties"],
            )
            for c in rec["cases"]
        }
        assert obs == examples[ctx] and len(obs) == len(rec["cases"])
        for i, k in enumerate(arms):
            d = rec["decisions"][k]
            for z, key in enumerate(("won", "gained", "lost", "ties", "exact")):
                assert d[key] == totals[ctx, i, z]
            u = flips[ctx, i]
            assert d["reverse"] == int(u.sum())
            if "." in k:
                s, label = k.split(".")
                common = flips[ctx, arms.index(s + ".source")] & u
                assert d["shared"] == int(common.sum())
                if "mediated" in d:
                    alt = (
                        label[:-2] + "Stop"
                        if label.endswith("38")
                        else {"early": "earlyOff", "all": "allOff", "allOff": "all"}[
                            label
                        ]
                    )
                    z = common & ~flips[ctx, arms.index(s + "." + alt)]
                    assert d["mediated"] == int(z.sum())
                    assert d["blocks"] == [int(z[:96].sum()), int(z[96:].sum())]
                    assert d["cues"] == z.sum((0, 1, 3)).tolist()
                    if label.endswith("38"):
                        assert d["retained"] == int(
                            (z & flips[ctx, arms.index(k[:-2])]).sum()
                        )
            for m, metric in enumerate(("near", "far", "rival")):
                v = rec[metric]["values"][k]
                assert math.isclose(
                    energies[ctx, m, i].sum() / den[ctx, m], v["value"], rel_tol=1e-9
                )
                assert math.isclose(
                    loss[ctx, m, i].sum() / 3072, v["loss"], rel_tol=1e-9
                )
        for m, metric in enumerate(("near", "far")):
            verify_tests(
                dict(zip(arms, energies[ctx, m], strict=True)),
                dict(zip(arms, loss[ctx, m], strict=True)),
                rec[metric]["tests"],
            )


def test_recount_all_544_contrasts_and_96_arm_ranks():
    if not (p.ROOT / "pivot-crossroads.json").exists():
        pytest.skip("private scores absent")
    recount(p.ROOT)
