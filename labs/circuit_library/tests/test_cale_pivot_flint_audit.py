"""Audit raw scalar decisions and paired tails, independently of the batched scorer."""

import json

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_flint as p


def samples(raw, i, j):
    g = i // 8
    panel = p.PANELS[g]
    out = []
    for n, pair in enumerate(p.pairs()[96 * g : 96 * g + 96]):
        branch = int(pair[0][-1] != panel[j])
        idx = 2 * (n // 3) + branch
        row = raw[n % 3]["rows"][i]
        y = ord(pair[branch][-1 if i % 2 else 0]) - 33
        alt = ord(panel[1 - j]) - 33
        scores = {}
        for key in (*p.ARMS, *p.HELD):
            item = row["scores"][key]
            a, b = item["values"][idx]
            win = item["top"][idx][0] if a > b else -1
            if key == p.NATIVE:
                orig = win == y
            scores[key] = (int(win == y), int(orig and win == alt))
        out.append((row, idx, scores, y, alt, orig))
    return out


def state(samples, group, j, k, scope="initial"):
    result = []
    for r, idx, _, truth, opp, orig in samples:
        series = []
        for path, arm in (
            ("clean", "native.clean"),
            ("live", "core"),
            ("held", "core.7"),
        ):
            raw = r["reader"][path]
            others = raw["other"]
            v = dict(zip(others["top"][idx], others["values"][idx], strict=True))
            for a, token in enumerate(p.IDS):
                if (
                    scope == "joint"
                    or (scope == "own" and a // 2 == group)
                    or (scope == "foreign" and a // 2 != group)
                ):
                    v[token] = raw[k][idx][a]
                else:
                    v[token] = r["scores"][arm]["letters"][idx][token - 32]
            label = p.IDS[group * 2 + j]
            maximum = max(v.values())
            wins = {token for token, score in v.items() if score == maximum}
            mask = sum(1 << i for i, t in enumerate(p.IDS) if t in wins) + 64 * int(
                bool(wins.difference(p.IDS))
            )
            series.append(
                [
                    int(wins == {truth}),
                    int(orig and wins == {opp}),
                    v[label] - v[opp],
                    mask,
                ]
            )
        result.append(series)
    return np.array(result).transpose(1, 2, 0)


def test_all_7272_signs_and_recoveries_from_recorded_scores():
    raw = [
        json.loads((p.ROOT / f"pivot-427/flint-{j}.json").read_bytes())
        for j in range(3)
    ]
    result = json.loads((p.ROOT / "pivot-flint.json").read_bytes())
    assert result["tokens"] == [rec["tokens"] for rec in raw]
    assert result["tokens"] == [
        "f5dc5922ef06f0b306709389f6e9bc43cb1691a936ed008026d7c46911419af9",
        "7e09edcbadefc5ffe47d65b52db009aeb7e378596a8038e3d0cf103b7f089b6e",
        "c7942ee7d8388262268fe56c6d50ef1942ca898d899623570276de7c2a1e28ea",
    ]
    count = 0

    def check(d, k, x, y=0):
        nonlocal count
        audit_sign(d["tests"][k], x > y, x < y, 16384)
        count += 1

    def both(d, k, x, y):
        check(d, k + ".more", x, y)
        check(d, k + ".less", y, x)

    for i in range(1, 24, 2):
        g = i // 8
        for j, ch in enumerate(p.PANELS[g]):
            tag = ".".join((p.PANELS[g], *p.FRAMES[i % 8][:2]))
            cell = result["cells"][tag + "." + ch]
            route = cell["route"]
            last, first = samples(raw, i, j), samples(raw, i - 1, j)

            def scores(k, c=1, rows=last):
                return np.array([z[2][k][c] for z in rows])

            for k in (*p.ARMS, *p.HELD):
                for label, rows in (("last", last), ("first", first)):
                    summary = result["frames"][tag][label]["scores"][k][j]
                    assert [summary["C"], summary["T"]] == [
                        scores(k, c, rows).sum() for c in range(2)
                    ]
            for k in ("15", "core", "core.7"):
                check(route, k + ".zero", scores(k))
                check(route, k + ".correct", scores(p.NATIVE, 0), scores(k, 0))
                check(route, k + ".first", scores(k), scores(k, 1, first))
                for side in ("plus", "minus"):
                    check(
                        route,
                        k + "." + side,
                        scores(k),
                        scores(
                            k.split(".")[0]
                            + "."
                            + side
                            + (".7" if k.endswith(".7") else "")
                        ),
                    )
            check(route, "restore.drop", scores("15"), scores("rest"))
            check(route, "restore.wins", scores("rest", 0), scores("15", 0))
            for side in ("plus", "minus"):
                check(route, "restore." + side, scores("back." + side), scores("rest"))
            ref = state(last, g, j, None)
            control = state(first, g, j, None)
            drift = {}
            for mode, rec in cell["edits"].items():
                pair = rec["interference"]
                primary = {}
                for scope in ("own", "joint", "foreign"):
                    primary[scope] = (
                        state(last, g, j, mode, scope),
                        state(first, g, j, mode, scope),
                    )
                u, z = primary["own"]
                v, w = primary["joint"]
                f, h = primary["foreign"]
                for q, (a, b) in enumerate(((u, v), (z, w))):
                    other = (f, h)[q]
                    initial = (ref, control)[q]
                    for t, path in enumerate(("clean", "live", "held")):
                        changed = pair["changes"][("last.", "first.")[q] + path]
                        assert changed == [
                            int((a[t, 3] != b[t, 3]).sum()),
                            int((initial[t, 3] != other[t, 3]).sum()),
                        ]
                        if not q:
                            both(pair, path + ".correct", b[t, 0], a[t, 0])
                            if t:
                                both(
                                    pair,
                                    path + ".both",
                                    b[t, 0] * b[0, 0] * ref[t, 1],
                                    a[t, 0] * a[0, 0] * ref[t, 1],
                                )
                drift[mode] = abs(ref[0, 2] - u[0, 2])
                if not mode.startswith("mean."):
                    both(pair, "drift", drift["mean." + mode[-1]], drift[mode])
                for scope in ("own", "joint"):
                    record = rec[scope]
                    main, front = primary[scope]
                    assert record["stable"] == int((drift[mode] <= 1).sum())
                    assert record["kept"] == (main[0, 0] * ref[0, 0]).sum()
                    assert record["first_kept"] == (front[0, 0] * control[0, 0]).sum()
                    rotations = [
                        state(last, g, j, mode + s, scope) for s in ("_plus", "_minus")
                    ]
                    for t, path in ((1, "live"), (2, "held")):
                        totals = record["paths"][path]
                        assert totals["restored"] == (main[t, 0] * ref[t, 1]).sum()
                        assert (
                            totals["both"]
                            == (main[t, 0] * ref[t, 1] * main[0, 0]).sum()
                        )
                        for side, y in zip(
                            ("base", "plus", "minus"), (ref, *rotations), strict=True
                        ):
                            check(
                                record, path + ".suppress." + side, y[t, 1], main[t, 1]
                            )
                            check(
                                record, path + ".restore." + side, main[t, 0], y[t, 0]
                            )
                            check(
                                record,
                                path + ".response." + side,
                                y[0, 2] - y[t, 2],
                                main[0, 2] - main[t, 2] + int(side == "base"),
                            )
    assert result["count"] == count == 7272
