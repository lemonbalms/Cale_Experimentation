"""Scalar replay of every sign and choice from the compact vocabulary results."""

import json

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_hazel as p

TOKENS = [
    "81a574e6252a9e7c108b208834ba0c710782b4f05fdad2e7ec6f2e0208dbacef",
    "822fe54ebcb04d6c5aa8f0f0f8fe16839a35719aaab4c2745c8c374eb3245688",
    "c40c8bcee9c7b00f8f3ec4e83785e85901c17526d266fd7e2ada34b6e6cb9c01",
]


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


def geometry(rows, summary, level):
    raw = np.asarray([row["rotations"][level]["scaled"][idx] for row, idx, *_ in rows])
    for key, items in (("group", raw.reshape(32, 6, 3, 3).sum(0)), ("individual", raw)):
        mismatches = 0
        for mat in items:
            a, b, c = np.sqrt(mat.diagonal())
            mismatches += int(a == 0 or min(b, c) < 0.95 * a or max(b, c) > 1.05 * a)
        assert mismatches == summary["scaled"][key]["miss"]
    for name in ("axis", "value", "dropT1", "dropT8", "dropT32"):
        failed = zero = 0
        for worker in range(3):
            for j in range(2):
                terms = []
                for row, n, *_ in rows[worker * 2 + j :: 6]:
                    terms.append(
                        row["turns"][level][n]
                        if name == "axis"
                        else row["rotations"][level][name][n]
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

    ok = summary["input"]["group"]["matched"]
    if level == "36":
        for worker in range(3):
            for j in range(2):
                group = rows[worker * 2 + j :: 6]
                length = np.sqrt(
                    sum(row["turns"][level][n][0][0] for row, n, *_ in group) / 32
                )
                projection = (
                    sum(row["projected"][level][n] for row, n, *_ in group) / 32
                )
                ok = (
                    ok
                    and min(length, projection) >= 34.2
                    and max(length, projection) <= 37.8
                )
    assert summary["input"]["valid"] == ok


def preconditions(rows, baseline):
    margins = []
    for row, n, _, token, _, correct in rows:
        z = row["scores"][p.NATIVE]
        margin = (
            z["letters"][n][token - 32] - z["values"][n][int(z["top"][n][0] == token)]
        )
        assert correct == (margin > 0)
        margins.append(margin)
    blocks = np.reshape(margins, (4, 24, 2))
    wins = (blocks > 0).sum(axis=1)
    assert baseline["wins"] == wins.tolist()
    assert baseline["means"] == blocks.mean(1).tolist()
    assert baseline["eligible"] == bool(
        wins.min() >= 17 and wins.sum(0).min() >= 80 and blocks.mean(1).min() > 0
    )


def transitions(rec, a, b):
    ta, ca = a[2].astype(bool), a[1].astype(bool)
    tb, cb = b[2].astype(bool), b[1].astype(bool)
    assert rec == {
        k: x.sum(0).tolist()
        for k, x in zip(
            ("restored", "persist", "other", "new", "reverse"),
            (ta & cb, ta & tb, ta & ~cb & ~tb, (~ta) & tb, ca & tb),
            strict=True,
        )
    }


def test_independent_disjoint_sample_signs_and_decisions():
    raw = [
        json.loads((p.ROOT / f"pivot-437/hazel-{w}.json").read_bytes())
        for w in range(3)
    ]
    summary = json.loads((p.ROOT / "pivot-hazel.json").read_bytes())
    assert [v["tokens"] for v in raw] == summary["tokens"] == TOKENS
    count = 0

    def one(t, k, a, b=0):
        nonlocal count
        audit_sign(t["tests"][k], a > b, a < b, 16384)
        count += 1

    def both(t, k, a, b=0):
        one(t, k + ".more", a, b)
        one(t, k + ".less", b, a)

    def check_choices(rec, z):
        for k, (a, c, t) in z.items():
            assert rec[k] == {
                "gap": a.mean(0).tolist(),
                "C": c.sum(0).tolist(),
                "T": t.sum(0).tolist(),
            }

    for i in range(1, 24, 2):
        name = ".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))
        frame = summary["frames"][name]
        rows = unpack(raw, i)
        first = unpack(raw, i - 1)
        bd = unpack(raw, i % 8)
        preconditions(rows, frame["last"]["baseline"])
        preconditions(first, frame["first"]["baseline"])
        for key in ("core", "36"):
            for cue, data in (("first", first), ("last", rows)):
                geometry(data, frame[cue]["controls"][key], key)
            for j, path in enumerate(("held", "live")):
                rec = frame["results"][key][path]

                def load(data, arm, k=key, j=j):
                    return read(data, k, arm, j)

                z = {k: load(rows, k) for k in p.arms(key)}
                f = {k: load(first, k) for k in p.arms(key)}
                clean = {k: load(rows, k, p.NATIVE) for k in p.arms(p.NATIVE)}
                first_clean = {k: load(first, k, p.NATIVE) for k in p.arms(p.NATIVE)}
                check_choices(rec["choices"]["last"], z)
                check_choices(rec["choices"]["first"], f)
                check_choices(frame["last"]["weights"][path], clean)
                check_choices(frame["first"]["weights"][path], first_clean)
                original = int(clean["15"][1, :, 1].sum())
                unasked = int(first_clean["15"][1, :, 1].sum())
                passed = all(
                    frame[cue]["baseline"]["eligible"]
                    and frame[cue]["controls"][key]["input"]["valid"]
                    for cue in ("first", "last")
                )

                def delta(x, k):
                    return x["15"][0] - x[k][0]

                v = delta(z, "value")
                g = delta(z, "gate")
                joint = delta(z, "both")
                a, u = delta(z, "act32"), delta(z, "up32")
                vec = rec["vector"]
                transitions(vec["transitions"], z["value"], z["15"])
                for k, y in {
                    "value": v,
                    "gate": g,
                    "both": joint,
                    "value_over_gate": v - g,
                    "value_at_original_gate": joint - g,
                    "gate_at_original_value": joint - v,
                    "interaction": g + v - joint,
                    "act": a,
                    "up": u,
                    "act_over_up": a - u,
                    "product_interaction": a + u - delta(z, "dropT32"),
                    "act1": delta(z, "act1"),
                    "up1": delta(z, "up1"),
                    "act1_over_up1": delta(z, "act1") - delta(z, "up1"),
                    "product1_interaction": delta(z, "act1")
                    + delta(z, "up1")
                    - delta(z, "dropT1"),
                    "scaled.plus": delta(z, "dropT1") - delta(z, "scaled.plus"),
                    "scaled.minus": delta(z, "dropT1") - delta(z, "scaled.minus"),
                }.items():
                    assert y.mean(0).tolist() == vec["effects"][k]
                    both(vec, k, y[:, 1])
                one(vec["controls"], "first", v[:, 1], delta(f, "value")[:, 1])
                for side in (".plus", ".minus"):
                    other = (
                        load(rows, "15", key + side)[0]
                        - load(rows, "value", key + side)[0]
                    )
                    one(vec["controls"], "up" + side, v[:, 1], other[:, 1])
                    one(
                        vec["controls"],
                        "down" + side,
                        v[:, 1],
                        delta(z, "value" + side)[:, 1],
                    )
                relevant = passed and all(
                    frame[cue]["controls"][key]["remove"]["value"]["group"]["matched"]
                    for cue in ("last", "first")
                )
                relevant = (
                    relevant
                    and min(f[k][1, :, 1].sum() for k in ("15", "value"))
                    >= 0.95 * unasked
                )
                assert vec["valid"] == relevant
                assert vec["selective"] == (
                    relevant
                    and all(v["pass"] for v in vec["controls"]["tests"].values())
                    and vec["tests"]["value.more"]["pass"]
                    and vec["tests"]["value_over_gate.more"]["pass"]
                )
                for n in ("1", "8", "32"):
                    for op in ("drop", "keep", "zero"):
                        entry = rec["channels"][op + n]
                        label = op + "T" + n
                        checks = [
                            [int(f[m][1, :, 1].sum()), unasked] for m in ("15", label)
                        ]
                        if op == "zero":
                            checks.extend(
                                [
                                    [int(clean[label][1, :, 1].sum()), original],
                                    [int(first_clean[label][1, :, 1].sum()), unasked],
                                ]
                            )
                        assert entry["preserve"] == checks
                        valid = passed and all(
                            den > 0 and num >= 0.95 * den for num, den in checks
                        )
                        if op == "drop":
                            valid = valid and all(
                                frame[cue]["controls"][key]["remove"][label]["group"][
                                    "matched"
                                ]
                                for cue in ("first", "last")
                            )
                        assert entry["valid"] == valid

                        def score(group, col="T", k=key, op=op, n=n):
                            tag = op + col + n
                            if op == "keep":
                                return (
                                    load(group, tag, k)[0] - load(group, "value", k)[0]
                                )
                            loss = load(group, "15", k)[0] - load(group, tag, k)[0]
                            if op == "zero":
                                loss += (
                                    load(group, tag, p.NATIVE)[0]
                                    - load(group, "15", p.NATIVE)[0]
                                )
                            return loss

                        y = score(rows)
                        left, right = (
                            (z["value"], z[label])
                            if op == "keep"
                            else (z[label], z["15"])
                        )
                        transitions(entry["transitions"], left, right)
                        assert entry["delta"] == y.mean(0).tolist()
                        assert entry["raw"] == (right[0] - left[0]).mean(0).tolist()
                        one(entry, "positive", y[:, 1])
                        controls = {"first": score(first), "matched": score(rows, "M")}
                        if op == "drop":
                            for side in (".plus", ".minus"):
                                controls["up" + side] = score(rows, "T", key + side)
                                controls["down" + side] = delta(z, label + side)
                        for k, ctrl in controls.items():
                            assert ctrl.mean(0).tolist() == entry["controls"][k]
                            one(entry, k, y[:, 1], ctrl[:, 1])
                        extra = entry["extra"]
                        both(extra, "asymmetry", y[:, 1], y[:, 0])
                        both(extra, "correct", right[1, :, 1], left[1, :, 1])
                        both(extra, "partner", left[2, :, 1], right[2, :, 1])
                        if i >= 8:
                            scope = score(bd)
                            assert scope.mean(0).tolist() == entry["controls"]["BD"]
                            both(extra, "BD", y[:, 1], scope[:, 1])
                        assert entry["selective"] == (
                            entry["valid"]
                            and all(x["pass"] for x in entry["tests"].values())
                        )
    assert count == summary["count"] == 6912
