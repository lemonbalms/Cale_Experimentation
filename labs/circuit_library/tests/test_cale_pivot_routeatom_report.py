"""Reconstruct the interventions, all 939 tests and the held-out error sets."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_routeatom_report as r

p = r.p


def test_crossed_slots_preserve_common_members_and_reject_unreported_writes():
    base = np.zeros((3, 8, 2))
    base[..., 0] = np.arange(8)
    routes = {k: base.copy() for k in (*p.TERMS, "heads")}
    routes["h2"][1, :2, 0] = [1, 0]
    routes["h3"][2, 7, 0] = 18
    raw = {k: np.zeros((3, 2)) for k in p.ARMS}
    touched = r.audit.confirm(raw, routes)
    assert touched.sum() == 1 and touched[2, p.SLOTS.index("h3.7")]
    for field in ("restored", "order", "one.h2.4", "omit.h2.7", "altMember"):
        raw[field][1, 0] = 1.0
        with pytest.raises(ValueError):
            r.audit.confirm(raw, routes)
        raw[field][1, 0] = 0


def test_counterfactuals_do_not_count_empty_cases_or_nonpositive_ties():
    y = np.zeros((3, 768, 14))
    y[..., 5] = 1
    z = {k: y.copy() for k in p.ARMS}
    ok = np.ones((3, 768), dtype=bool)
    assert not r.predictions(z, ok)["second.mix"]["exactA"]
    z["15"][0, 1, 3] = 32
    z["second.mix"][0, 1, 3] = 32
    assert r.predictions(z, ok)["second.mix"]["exactA"]
    z["second.mix"][0, 1, 6] = 1
    z["second.mix"][0, 2, 3] = 32
    assert r.predictions(z, ok)["second.mix"]["A"] == [1, 0, 1, 1]


def test_isolated_changes_are_excluded_from_additivity():
    z = {k: np.zeros(768) for k in p.ARMS}
    for i, key in enumerate(p.SLOTS[:2]):
        z["one." + key][:] = i + 1
        z["omit." + key][:] = 2 - i
    z["member"][:] = 3
    for key in p.SLOTS[2:]:
        z["omit." + key][:] = 3
    counts = np.ones(768, dtype=int)
    q, _ = r.sparse(z, counts)
    assert not q["eligible"] and q["one"]["R"] is None
    counts[:] = 2
    q, _ = r.sparse(z, counts)
    assert q["eligible"] and q["one"]["R"] == q["omit"]["R"] == 1
    assert q["one"]["pass"] and q["omit"]["pass"]
    counts[:87] = 0
    q, _ = r.sparse(z, counts)
    assert not q["eligible"] and not q["one"]["pass"]


def tail(test, d):
    n, k = int(np.count_nonzero(d)), int(np.count_nonzero(d > 0))
    probability = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert [test["positive"], test["negative"]] == [k, n - k]
    assert test["p"] == pytest.approx(probability, rel=1e-9, abs=0)
    means = d.reshape(8, 96).mean(1)
    np.testing.assert_allclose(means, test["means"], rtol=1e-9, atol=1e-12)
    assert test["pass"] == bool(means.min() > 0 and probability < 0.025 / 65536)


def verify_metric(m, z, count):
    tests = m["tests"]
    seen = set()

    def check(k, d):
        tail(tests[k], d)
        seen.add(k)

    diff = (z["15"] - z["native"]) ** 2
    loss = {k: (z["high." + k] - z["clean." + k]) ** 2 for k in m["D"]}
    for k, d in loss.items():
        assert m["D"][k]["value"] == pytest.approx(1 - d.sum() / diff.sum(), abs=1e-9)
        if k in ("h2", "h3", "p2"):
            check(k, diff - 2 * d)
        if k != "p2":
            check("p2>" + k, d - loss["p2"])
    for x, y in (("h2", "h3"), ("h3", "h2")):
        check(x + ">" + y, loss[y] - loss[x])
    den = (z["1"] - z["15"]) ** 2
    for k, q in m["R"].items():
        err = (z[k] - z["15"]) ** 2
        assert q["value"] == pytest.approx(1 - err.sum() / den.sum(), abs=1e-9)
        if k in ("second.mix", "second.mix1", "heads.mix1"):
            check(k, den - 2 * err)
    b, f = "heads.weights", "heads.fixed"
    for goal in ("15", "heads.mix"):

        def direct(a, c, target=goal):
            check(
                f"{a}>{c}@{target}", (z[c] - z[target]) ** 2 - (z[a] - z[target]) ** 2
            )

        direct(f, b)
        for a, c in (("member", "order"), ("altMember", "altOrder")):
            for left, right in ((f, c), (f, a), (a, b), (c, b), (a, c)):
                direct(left, right)
    keep = count > 1
    delta = z["member"] - z[b]
    base = np.where(keep, delta**2, 0)
    s = m["superposition"]
    support = (base > 0).reshape(8, 96).sum(-1)
    assert s["support"] == support.tolist() and s["eligible"] == bool(
        min(support) >= 10
    )
    for k, start, target in (("one", b, "member"), ("omit", "member", b)):
        individual = np.stack([z[k + "." + key] for key in p.SLOTS])
        prediction = individual.sum(0) - 31 * z[start]
        err = np.where(keep, (prediction - z[target]) ** 2, 0)
        check(k, base - 2 * err)
        if base.any():
            assert s[k]["R"] == pytest.approx(1 - err.sum() / base.sum(), abs=1e-9)
        assert s[k]["pass"] == (s["eligible"] and tests[k]["pass"])
    assert set(tests) == seen
    assert (
        sorted(
            k
            for k, t in tests.items()
            if t["pass"] and (k not in ("one", "omit") or s["eligible"])
        )
        == m["passed"]
    )
    return len(seen)


def read():
    y = np.full((9, len(p.ARMS), 768, 14), np.nan)
    flags = np.zeros((9, 768, 32), bool)
    for j in range(3):
        data = json.loads((p.ROOT / f"pivot-816/chain-{j}.json").read_bytes())
        for i, row in enumerate(data["rows"][1:37]):
            panel, role = divmod(i, 9)
            y[role, :, 192 * panel + j : 192 * (panel + 1) : 3] = row["scores"]
            for t, ids in enumerate(row["routers"]["heads"]["ids"]):
                n = panel * 192 + j + 3 * t
                for u, key in enumerate(("h2", "h3", "9", "1")):
                    flags[role, n, u * 8 : (u + 1) * 8] = [
                        x not in ids for x in row["routers"][key]["ids"][t]
                    ]
    assert np.isfinite(y).all()
    return y, flags


def test_complete_raw_reconstruction():
    f = p.ROOT / "pivot-routeatom.json"
    if not f.exists():
        pytest.skip("requires private 816 measurements")
    d = json.loads(f.read_bytes())
    y, flags = read()

    def wins(x):
        return x[..., 0] > x[..., 6]

    def select(x):
        return np.where(x[..., 5] == x[..., 6], -1, x[..., 3])

    n = 0
    for j, name in enumerate(("ko", "ko2", "en")):
        sl = slice(j * 3, j * 3 + 3)
        q = d["results"][name]
        b = dict(zip(p.ARMS, y[sl].swapaxes(0, 1), strict=True))
        correct = wins(b["native"])
        actual = select(b["15"])
        fail = correct & (actual == 32)
        assert q["A"] == [fail.sum(), fail.any(0).sum()]
        for k, row in q["predictions"].items():
            chosen = select(b[k])
            a = chosen == 32
            assert row["A"] == [
                fail.sum(),
                (a & fail).sum(),
                (a & correct & ~fail).sum(),
                (~a & fail).sum(),
            ]
            assert row["exactA"] == bool(
                fail.any() and np.array_equal(a & correct, fail)
            )
            assert row["wrong"][0] == ((chosen != actual) & correct).sum()
            assert row["wrongAll"][0] == (chosen != actual).sum()
        edits = q["lesions"]
        rescues = {}
        for k, e in edits["cuts"].items():
            selected = wins(b["high." + k])
            kept = wins(b["clean." + k])
            recovered = rescues[k] = selected & fail
            assert e["rescues"] == [recovered.sum(), recovered.any(0).sum()]
            assert e["loss"][0] == (correct & ~kept).sum()
            assert e["worst"] == (correct & ~kept).reshape(-1, 96).sum(-1).max()
            assert e["extra"][0] == (correct & wins(b["15"]) & ~selected).sum()
        for bits, a in edits["union"].items():
            m = fail.copy()
            for digit, key in zip(bits, ("h2", "h3", "p2"), strict=True):
                m &= rescues[key] == bool(int(digit))
            assert a == [m.sum(), m.any(0).sum()]
        for k, test in edits["tests"].items():
            a, c = k.split(">")
            tail(test, rescues[a].sum(0) - rescues[c].sum(0))
            n += 1
        for i, cell in enumerate(q["cells"]):
            for mode, m in cell["metrics"].items():
                z = {
                    k: x[i, :, 9] - x[i, :, 0]
                    if mode == "gold"
                    else 3 * x[i, :, 9] - x[i, :, 10] - x[i, :, 11] - x[i, :, 12]
                    for k, x in b.items()
                }
                n += verify_metric(m, z, flags[sl][i].sum(-1))
        for i, key in enumerate(p.SLOTS):
            exposed = flags[sl][..., i] & correct
            assert q["slots"][key]["active"][0] == exposed.sum()
            for k, start in (("one", "heads.weights"), ("omit", "member")):
                changed = (select(b[k + "." + key]) != select(b[start])) & exposed
                assert q["slots"][key][k]["changes"] == [
                    changed.sum(),
                    changed.any(0).sum(),
                ]
    assert d["tests"] == n == 939
    from experiments.cale import pivot_routeatom_view as v

    assert v.tabulate(d) == (p.ROOT / "PIVOT_ROUTEATOM_TABLES.md").read_text()
