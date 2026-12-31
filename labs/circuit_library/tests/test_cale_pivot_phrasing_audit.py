"""Recount all 135,144 directional decisions from raw logits in a different order."""

import json
from itertools import product
from math import comb, isclose

import numpy as np
import pytest

from experiments.cale import pivot_phrasing as p
from experiments.cale import pivot_phrasing_verify as verify


def signs(actual, signed, valid):
    pos, neg = int((signed > 0).sum()), int((signed < 0).sum())
    tail = sum(comb(pos + neg, i) for i in range(neg + 1)) / 2 ** (pos + neg)
    net = np.sign(signed).reshape(4, 24).sum(axis=1)
    ok = bool(valid and tail < 0.025 / 524288 and signed.mean() > 0 and net.min() > 0)
    assert actual["positive"] == pos and actual["negative"] == neg
    assert actual["quarters"] == net.tolist()
    assert isclose(actual["p"], tail, rel_tol=1e-9)
    assert actual["passed"] == ok
    assert isclose(actual["mean"], signed.mean(), rel_tol=1e-9, abs_tol=1e-10)


def compare(stored, values, valid, bad):
    assert set(values) == set(stored["tests"])
    for k, v in values.items():
        signs(stored["tests"][k]["positive"], v, valid and k not in bad)
        signs(stored["tests"][k]["negative"], -v, valid and k not in bad)
    return 2 * len(values)


def oracle(f, post):
    def j(k, v, g=0):
        # Direct inclusion-exclusion on the eight raw logits.
        return sum(
            (-1) ** (a + b + c) * f[p.arm(a, g, "none" if b else k, "none" if c else v)]
            for a, b, c in product(range(2), repeat=3)
        )

    total = j("all", "all")
    out = {
        "total": total,
        "opposite": j("all", "all", 1),
        "border": 0.5 * (total + j("no_active", "no_active"))
        - j("no_border", "no_border"),
    }
    for back in (False, True):
        s = "back." if back else "put."
        for name in ("user", "assistant", "late", "active", "early", "markers"):
            out[s + name] = total - j("all", "no_" + name) if back else j("all", name)
        for tag, control in (
            ("excess34", "early"),
            ("excess59", "markers"),
            ("lead", "assistant"),
        ):
            out[s + tag] = (
                out[s + ("user" if tag == "lead" else "late")] - out[s + control]
            )
        out[s + "half"] = out[s + "late"] - 0.5 * total
        out[s + "halfActive"] = out[s + "active"] - 0.5 * total
    if post:
        return out

    def phi(key):
        a = f[p.arm(*p.CONDITIONS[key])]
        both = a - f[key + ".MD"]
        diff = f[key + ".M"] - f[key + ".D"]
        return {
            "D": (both + diff) / 2,
            "M": (both - diff) / 2,
            "L": a - f[key + ".L"],
            "offset": (diff - 3 * both) / 4,
        }

    native = f["native"]
    swap = f[p.arm(1, 0, "all", "all")]
    out.update(
        D=phi("base")["D"],
        offset=phi("base")["offset"],
        flip=native - f["flip"],
        restoreD=f["restoreD"] - swap,
        overRest=f["restoreD"] - f["restoreRest"],
        overQ=f["matchQ"] - f["flip"],
        overL=f["matchL"] - f["flip"],
    )
    for tag in ("user", "assistant", "late"):
        for side in ("put", "back"):
            back = side == "back"
            key = side + "_" + tag
            stem = side + "." + tag + "."
            ref = "swap" if back else "base"
            a = swap if back else native
            end = f[
                p.arm(
                    int(back),
                    0,
                    "all" if back else "none",
                    ("no_" if back else "") + tag,
                )
            ]
            partial = f["only_" + key]
            sign = 1 if back else -1
            out[stem + "change"] = sign * (end - a)
            out[stem + "viaD"] = sign * (partial - a)
            out[stem + "viaRest"] = sign * (end - partial)
            for name, x in phi(key).items():
                out[stem + name] = sign * (x - phi(ref)[name])
    return out


def hard(y):
    return (y[:, 0] == y[:, 4]) & (y[:, 4] > y[:, 5])


def review_choices(stored, y):
    a = y["native"]
    swap = y[p.arm(1, 0, "all", "all")]
    lost = hard(a) & ~hard(swap)
    repairs = []
    for s in ("user", "assistant", "late", "markers", "early"):
        post = hard(y[p.arm(1, 0, "all", "no_" + s)])
        returned = lost & post
        repairs.append(returned)
        assert stored["overlap"][s] == returned.sum()
        assert stored["rescue"][s]["newLoss"] == (hard(a) & hard(swap) & ~post).sum()
    assert stored["overlap"]["both"] == (repairs[1] & repairs[2]).sum()
    for name, edit in (("swap", swap), ("flip", y["flip"])):
        failure = hard(a) & ~hard(edit)
        unique = edit[:, 4] > edit[:, 5]
        strata = [v for k, v in stored["strata"].items() if k.startswith(name)]
        assert sum(s["lost"] for s in strata) == failure.sum()
        assert (
            sum(s["runnerWon"] for s in strata)
            == (failure & unique & (edit[:, 2] == a[:, 3])).sum()
        )
        assert (
            sum(s["rival"] for s in strata)
            == (failure & unique & (edit[:, 1] == edit[:, 4])).sum()
        )
        assert (
            sum(s["lostNear"] for s in strata)
            == (failure & (a[:, 4] - a[:, 5] <= 1)).sum()
        )
    return lost.astype(float), repairs[2].astype(float)


def check_shard(j, doc, acc):
    jobs, meta = verify.load(j)
    assert meta == doc["sources"][j]
    count = 0
    for i, z in product(range(48), range(2)):
        b, c, w, q = i // 24, i // 8 % 3, j * 4 + i // 2 % 4, i % 2
        row = doc["rows"][96 * j + 2 * i + z]
        assert [row[k] for k in ("block", "context", "word", "cue", "placement")] == [
            b,
            c,
            w,
            q,
            z,
        ]

        def join(idx, fn, jobs=jobs):
            return np.stack([fn(t[idx]) for t in jobs], 1).reshape(96, -1)

        ok = True
        for q1, z1 in product(range(2), repeat=2):
            a = join((i // 2) * 2 + q1, lambda t, z1=z1: t["live"]["native"][z1::2])
            margin = (a[:, 0] - np.where(a[:, 0] == a[:, 4], a[:, 5], a[:, 4])).reshape(
                4, 24
            )
            ok = bool(
                ok
                and (margin > 0).sum() >= 80
                and (margin > 0).sum(1).min() >= 17
                and margin.mean(1).min() > 0
            )
        assert row["valid"] == ok
        bad = set()
        for dim in ("Q", "L"):
            k = "match" + dim
            a, d, u = join(i, lambda t, k=k, z=z: t["dose"][k][z::2]).T
            failed = (a <= 0) | (d <= 0) | (u < 0.95 * a) | (u > 1.05 * a)
            assert row["dose"][k]["failed"] == failed.sum()
            if failed.any():
                bad.add("over" + dim)
        raw = join(i, lambda t, z=z: np.asarray(t["post"]).T[z::2])
        local = {p.arm(*corner): raw[:, n] for n, corner in enumerate(p.CORNERS)}
        count += compare(row["post"], oracle(local, True), ok, bad)
        for stage in p.READS:
            y = {
                k: join(i, lambda t, k=k, s=stage, z=z: t[s][k][z::2]) for k in p.NAMES
            }
            vals = oracle({k: v[:, 0] - v[:, 1] for k, v in y.items()}, False)
            count += compare(row[stage], vals, ok, bad)
            loss, save = review_choices(row[stage], y)
            if stage == "live":
                acc[b, c, w, q, z] = (
                    ok,
                    "overL" in bad,
                    np.stack(
                        [
                            vals["put.lead"],
                            vals["D"],
                            vals["overL"],
                            vals["border"],
                            loss,
                            save,
                        ]
                    ),
                )
    return count


@pytest.mark.skipif(
    not (p.ROOT / "pivot-phrasing.json").exists(), reason="private intervention scores"
)
def test_every_direction_and_every_frame_pair_use_the_measured_stem():
    doc = json.loads((p.ROOT / "pivot-phrasing.json").read_bytes())
    data = {}
    n = sum(check_shard(j, doc, data) for j in range(4))
    assert len(data) == 384
    rng = np.random.default_rng(778694)
    weights = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    )
    for c, t in enumerate(doc["panels"]):
        for q, edges in enumerate(t["edges"]):
            assert len(edges) == 15
            for e in edges:
                left, right = e["left"], e["right"]
                assert (p.MASKS[right] - p.MASKS[left]) == (
                    127 if e["slot"] == -1 else 2 ** e["slot"]
                )
                both = []
                for b in range(2):
                    ok, bad, values = zip(
                        *(data[b, c, w, q, z] for w in (left, right) for z in range(2)),
                        strict=True,
                    )
                    diff = np.diff(
                        np.array(values).reshape(2, 2, 6, 96).mean(1), axis=0
                    )[0]
                    n += compare(
                        e["blocks"][b],
                        dict(zip(p.ENDPOINT, diff, strict=True)),
                        all(ok),
                        {"overL"} if any(bad) else set(),
                    )
                    both.append(diff.T)
                means = np.vstack(both)
                draws = weights @ means / 192
                bounds = np.quantile(draws, [0.025, 0.975], axis=0)
                for col, k in enumerate(p.ENDPOINT):
                    assert np.allclose(
                        e["ci"][k],
                        [bounds[0, col], means[:, col].mean(), bounds[1, col]],
                        atol=1e-9,
                        rtol=1e-9,
                    )
        for b, z in product(range(2), repeat=2):
            ok, bad, items = zip(
                *(data[b, c, w, q, z] for w in range(2) for q in range(2)), strict=True
            )
            a, d, f, l = items
            pairs = {
                "firstLayout": f[2] - a[2],
                "lastBorder": l[3] - d[3],
                "swapLoss": ((l[4] - d[4]) + (f[4] - a[4])) / 2,
                "listBorder": a[3] - d[3],
                "listLayout": d[2] - a[2],
            }
            n += compare(
                t["originals"]["byPlacement"][b * 2 + z],
                pairs,
                all(ok),
                {"listLayout", "firstLayout"} if any(bad) else set(),
            )
    assert n == doc["tails"] == 135144


def test_independent_contrasts_agree_for_perturbed_bf16_scale_inputs():
    from experiments.cale import pivot_phrasing_report as r

    rng = np.random.default_rng(694)
    f = {k: rng.integers(-256, 256, size=96) / 8 for k in p.NAMES}
    d = r.local(f)[0] | r.downstream(f)[0]
    out = oracle(f, False)
    assert d.keys() == out.keys()
    assert all(np.array_equal(d[k], out[k]) for k in d)
