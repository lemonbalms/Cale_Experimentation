"""Independent replay from native top tokens and the seven raw fields per intervention."""

import json
from itertools import permutations

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_grove as p

TOKENS = [
    "a45ffc17252da90456c81e3591251bd0c64dc8d7d265993ae611522c7ac546a3",
    "a2669feceac7c4ea79b3104ba5e976f557efb075d7512e90fcfae0fc133957dc",
    "e8ec05951bb06594f04b5940064f24b2fa9c5b5dbf15d5395948363670c7bf5f",
]
BITS = {"input": 1, "route": 2, "shared": 4, "gain": 8}


def unpack(raw, i):
    start = i // 8 * 96
    x, y = [ord(v) - 33 for v in p.PANELS[i // 8]]
    rows = []
    for n, pair in enumerate(p.pairs()[start : start + 96]):
        for token, alt in ((x, y), (y, x)):
            idx = 2 * (n // 3) + int(ord(pair[0][-1]) - 33 != token)
            word = pair[idx % 2]
            assert ord(word[-1]) - 33 == token
            row = raw[n % 3]["rows"][i]
            native = row["scores"]["native.clean"]
            first = ord(word[0]) - 33
            truth = token if i % 2 else first
            a, b = native["values"][idx]
            orig = native["top"][idx][0] == truth and a > b
            rows.append((row, idx, token == y, truth, alt, orig))
    return rows


def read(rows, key, arm, path):
    out = []
    for row, idx, right, truth, alt, ok in rows:
        x, y, f, win, runner, v, w = row["cross"][key][str(arm)][path][idx]
        assert v >= w and runner != win and v >= max(x, y, f)
        out.append(
            [
                y - x if right else x - y,
                int(ok and win == truth and v > w),
                int(ok and win == alt and v > w),
            ]
        )
    return np.array(out).reshape(96, 2, 3).transpose(2, 0, 1)


def audit_geometry(rows, summary, level):
    # Pairing in each worker can be flipped. Rebuild the endpoint sums directly.
    for j in range(2):
        missing = []
        l1 = []
        for row, n, *_ in rows[j::2]:

            def sparse(name, row=row, n=n):
                v = row["routes"][name]
                return dict(zip(v["ids"][n], v["weight"][n], strict=True))

            a, b = sparse(p.NATIVE), sparse(level)
            missing.append(len(set(a) - set(b)))
            l1.append(sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)))
        assert summary["route"]["replaced"][j] == sum(missing) / 96
        assert summary["route"]["same_set"][j] == missing.count(0)
        assert abs(summary["route"]["weight_l1"][j] - sum(l1) / 96) < 1e-10
    for name in ("axis", "whole", "value", *BITS):
        failed = zero = 0
        for worker in range(3):
            for j in range(2):
                terms = []
                for row, n, *_ in rows[worker * 2 + j :: 6]:
                    terms.append(
                        row["turns"][level][n]
                        if name == "axis"
                        else row["removal"][level][name][n]
                    )
                assert len(terms) == 32
                gram = np.sum(terms, axis=0)
                size = np.sqrt(gram.diagonal())
                ok = bool(min(size) > 0)
                zero += not ok
                if ok:
                    ok = all(
                        0.95 <= size[i] / size[0] <= 1.05
                        and abs(gram[i, 0]) <= 0.05 * size[i] * size[0]
                        for i in (1, 2)
                    )
                failed += not ok
        rec = summary["input"] if name == "axis" else summary["remove"][name]
        assert rec["group"]["misses"] == failed and rec["group"]["zeros"] == zero
        assert rec["group"]["matched"] == (failed == 0)


def test_replay_all_paired_comparisons_and_transition_partitions():
    raw = [
        json.loads((p.ROOT / f"pivot-433/grove-{w}.json").read_bytes())
        for w in range(3)
    ]
    summary = json.loads((p.ROOT / "pivot-grove.json").read_bytes())
    assert TOKENS == summary["tokens"] == [v["tokens"] for v in raw]
    checked = set()

    def one(record, k, a, b=0):
        rec = record["tests"][k]
        assert id(rec) not in checked
        checked.add(id(rec))
        audit_sign(rec, a > b, a < b, 16384)
        return rec["pass"]

    def both(record, k, v):
        one(record, k + ".less", -v)
        return one(record, k + ".more", v)

    def compare(obj, a, b):
        assert obj["gap"] == (b[0] - a[0]).mean(0).tolist()
        outcomes = obj["transitions"]
        for j in (0, 1):
            assert outcomes["restored"][j] == sum(a[2, :, j] * b[1, :, j])
            assert outcomes["persist"][j] == sum(a[2, :, j] * b[2, :, j])
            assert outcomes["other"][j] == sum(
                a[2, :, j] * (1 - b[2, :, j] - b[1, :, j])
            )
            assert outcomes["new"][j] == sum((1 - a[2, :, j]) * b[2, :, j])
            assert outcomes["reverse"][j] == sum(a[1, :, j] * b[2, :, j])
        x, y = (b[0] - a[0]).T
        both(obj, "correct", b[1, :, 1] - a[1, :, 1])
        both(obj, "suppress", a[2, :, 1] - b[2, :, 1])
        return {"Y": both(obj, "Y", y), "diff": both(obj, "diff", y - x)}

    for i in range(1, 24, 2):
        tag = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        f = summary["frames"][tag]
        last, first = [unpack(raw, n) for n in (i, i - 1)]
        for level in ("core", "36"):
            audit_geometry(first, f["first"]["controls"][level], level)
            audit_geometry(last, f["last"]["controls"][level], level)
            for j, path in enumerate(("held", "live")):
                rec = f["results"][level][path]
                values = {arm: read(last, level, arm, j) for arm in rec["choices"]}
                for name, (g, c, t) in values.items():
                    item = rec["choices"][name]
                    assert item == {
                        "gap": g.mean(0).tolist(),
                        "C": c.sum(0).tolist(),
                        "T": t.sum(0).tolist(),
                    }
                full = values["15"]
                compare(rec["value_over_gain"], values["8"], values["7"])
                total = {k: np.zeros((96, 2)) for k in BITS}
                for order in permutations(BITS):
                    start = 0
                    for k in order:
                        end = start + BITS[k]
                        total[k] += values[str(end)][0] - values[str(start)][0]
                        start = end
                for name, z in total.items():
                    item = rec["order"][name]
                    assert item["mean"] == (z.mean(0) / 24).tolist()
                    for k, a in (
                        ("X", z[:, 0]),
                        ("Y", z[:, 1]),
                        ("diff", z[:, 1] - z[:, 0]),
                    ):
                        both(item, k, a)
                for name, bit in {"whole": 15, "value": 7, **BITS}.items():
                    block = rec["blocks"][name]
                    m = 15 - bit
                    ablated = values[str(m)]
                    ok = compare(block["drop"], ablated, full)
                    compare(block["alone"], values["0"], values[str(bit)])
                    changed = full[0] - ablated[0]
                    a, b = read(first, level, m, j), read(first, level, 15, j)
                    assert block["first_kept"] == [sum(a[1, :, 1]), sum(b[1, :, 1])]
                    valid = all(
                        f[q]["baseline"]["eligible"]
                        and f[q]["controls"][level]["input"]["valid"]
                        and f[q]["controls"][level]["remove"][name]["group"]["matched"]
                        for q in ("last", "first")
                    )
                    valid = valid and min(block["first_kept"]) >= 0.95 * sum(
                        row[-1] for row in first[1::2]
                    )
                    assert block["valid"] == valid
                    for stem in ("down", "up", "first"):
                        for s in [""] if stem == "first" else [".plus", ".minus"]:
                            if stem == "first":
                                control = b[0] - a[0]
                            elif stem == "down":
                                control = full[0] - values[name + s][0]
                            else:
                                control = (
                                    read(last, level + s, 15, j)[0]
                                    - read(last, level + s, m, j)[0]
                                )
                            assert (
                                block["controls"][stem + s] == control.mean(0).tolist()
                            )
                            for metric, z in (("Y", [0, 1]), ("diff", [-1, 1])):
                                hit = one(
                                    block,
                                    metric + "." + stem + s,
                                    changed @ z,
                                    control @ z,
                                )
                                ok[metric] &= hit and valid
                        for metric in ok:
                            target = {"down": "block", "up": "input", "first": "task"}[
                                stem
                            ]
                            assert block["criteria"][metric][target] == ok[metric]
    assert len(checked) == summary["count"] == 9024
