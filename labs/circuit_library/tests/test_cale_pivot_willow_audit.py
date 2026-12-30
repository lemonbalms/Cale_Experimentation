"""Independent raw token, score, response and exact paired sign replay."""

import json

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_willow as p

TOKENS = [
    "1e407e4c88a8c39c3f67e4ca8cd3f2a77637d4be0f187d6c783dee31d7399758",
    "3d1b009bf2424f9dec6975d11ab60d519ae0c96c63b71c9537381993d822170d",
    "acb98d69dcad8abe161b6824325e71f38bf856c069384bfc0954264f616b8090",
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
            rows.append((row, idx, token == y, truth, alt, orig, bool(i % 2)))
    return rows


def read(rows, key, arm, path):
    out = []
    for row, idx, right, truth, alt, ok, final in rows:
        x, y, f, win, runner, v, w = row["cross"][key][str(arm)][path][idx]
        assert v >= w and runner != win and v >= max(x, y, f)
        answer = (y if right else x) if final else f
        lead = answer - (w if win == truth else v)
        assert (lead > 0) == (win == truth and v > w)
        out.append(
            [
                y - x if right else x - y,
                int(ok and win == truth and v > w),
                int(ok and win == alt and v > w),
                lead,
            ]
        )
    return np.array(out).reshape(96, 2, 4).transpose(2, 0, 1)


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


def test_all_signs_and_margins():
    raw = [
        json.loads((p.ROOT / f"pivot-441/willow-{i}.json").read_bytes())
        for i in range(3)
    ]
    rec = json.loads((p.ROOT / "pivot-willow.json").read_bytes())
    assert [r["tokens"] for r in raw] == rec["tokens"] == TOKENS
    n = 0

    def one(row, key, a, b=0):
        nonlocal n
        audit_sign(row["tests"][key], a > b, a < b, 16384)
        n += 1

    def both(row, key, a, b=0):
        one(row, key + ".more", a, b)
        one(row, key + ".less", b, a)

    def contrast(row, values):
        a, b, c, d = values
        for label, delta in {
            "first": b - a,
            "second": c - a,
            "first_given_second": d - c,
            "second_given_first": d - b,
            "joint": d - a,
            "interaction": (d - c) - (b - a),
        }.items():
            assert row["changes"][label] == delta.mean(0).tolist()
            both(row, label, delta[:, 1])

    def choices(row, arms):
        for k, v in arms.items():
            assert row[k] == {
                "gap": v[0].mean(0).tolist(),
                "lead": v[3].mean(0).tolist(),
                "C": v[1].sum(0).tolist(),
                "T": v[2].sum(0).tolist(),
            }

    def response(data, key, out):
        z = {}
        for mode in ("original", "plain", "shield", "plus", "minus"):

            def get(k, mode=mode):
                return np.asarray(
                    [v["responses"][k][mode][idx] for v, idx, *_ in data]
                ).reshape(96, 2, 4)

            y = get(key) - get(p.NATIVE)
            z[mode] = abs(y[:, 1])
            assert out["data"][mode]["mean"] == y.mean(0).tolist()
            assert np.allclose(out["data"][mode]["rms"], np.sqrt((y * y).mean(0)))
            for source, field in ((p.NATIVE, "native_sign"), (key, "changed_sign")):
                words = get(source)
                for j in range(2):
                    values = words[:, j, 1].tolist()
                    t = out["data"][mode][field]
                    for label, col in (("correct", 1), ("product_correct", 3)):
                        assert t[label][j] == sum(
                            (2 * j - 1) * v > 0 for v in words[:, j, col]
                        )
                    assert t["positive"][j] == sum(v > 0 for v in values)
                    assert t["negative"][j] == sum(v < 0 for v in values)
                    assert t["zero"][j] == values.count(0)
                    assert t["gate_positive"][j] == sum(v > 0 for v in words[:, j, 0])
            assert (
                out["data"][mode]["flip"]
                == ((get(p.NATIVE)[:, :, 1] * get(key)[:, :, 1]) < 0).sum(0).tolist()
            )
        for i, part in enumerate(("gate", "up", "act", "product")):
            for mode in ("original", "plus", "minus"):
                one(out, part + "." + mode, z[mode][:, i], z["shield"][:, i])
            assert out["suppressed"][part] == all(
                out["tests"][part + "." + m]["pass"]
                for m in ("original", "plus", "minus")
            )

    gram = np.array(raw[0]["rows"][0]["gram"])
    good = []
    for a in gram:
        size = np.sqrt(a.diagonal())
        good.append(
            all(
                0.95 <= size[i] / size[1] <= 1.05
                and abs(a[i, 1]) <= 0.05 * size[i] * size[1]
                for i in (2, 3)
            )
        )
    assert good == rec["edits"]["valid"]

    for i in range(1, 24, 2):
        frame = rec["frames"][".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))]
        last, first, bd = [unpack(raw, k) for k in (i, i - 1, i % 8)]
        for k in ("core", "36"):
            book = frame[k]
            response(last, k, book["responses"])
            response(first, k, book["first"])
            eligible = all(
                frame[q]["base"]["eligible"]
                and frame[q]["controls"][k]["input"]["valid"]
                for q in ("last", "first")
            )
            matrix = []
            for j, path in enumerate(("held", "attention", "mlp", "live")):
                row = book[path]

                def load(data, source=k, j=j):
                    return {a: read(data, source, a, j) for a in p.arms(source)}

                z, f = load(last), load(first)
                base = load(last, p.NATIVE)
                other = load(first, p.NATIVE)
                matrix.append(z)
                for label, arms, native in (("last", z, base), ("first", f, other)):
                    choices(row["choices"][label], arms)
                    choices(frame[label]["native"][path], native)

                def loss(arm, tag):
                    return arm["15"][0] - arm[tag][0]

                def kept(cells, name, ref):
                    correct = ref["15"][1, :, 1].sum()
                    return correct > 0 and cells[name][1, :, 1].sum() >= 0.95 * correct

                for part in ("up", "gate", "both"):
                    out = row["weights"][part]
                    changes = {}
                    for m in ("plain", "shield", "plus", "minus"):
                        t = m + "." + part
                        changes[m] = loss(z, t) - loss(base, t)
                        assert changes[m].mean(0).tolist() == out["adjusted"][m]
                    y = changes["shield"][:, 1]
                    both(out, "loss", y)
                    for m in ("plus", "minus"):
                        one(out, m, y, changes[m][:, 1])
                    t = "shield." + part
                    one(out, "first", y, (loss(f, t) - loss(other, t))[:, 1])
                    both(out, "raw", loss(z, t)[:, 1])
                    both(out, "plain", changes["plain"][:, 1])
                    both(out, "asymmetry", y, changes["shield"][:, 0])
                    both(out, "correct", z["15"][1, :, 1], z[t][1, :, 1])
                    axis = {"gate": "gate", "up": "up", "both": "product"}[part]
                    check_geometry = {
                        "gate": good[0],
                        "up": good[1],
                        "both": all(good),
                    }[part]
                    assert out["valid"] == (
                        eligible
                        and check_geometry
                        and kept(base, t, base)
                        and kept(other, t, other)
                        and kept(f, t, other)
                        and kept(f, "15", other)
                    )
                    assert out["positive"] == (
                        out["valid"]
                        and book["responses"]["suppressed"][axis]
                        and all(
                            out["tests"][name]["pass"]
                            for name in ("loss.more", "plus", "minus", "first")
                        )
                    )
                for label in ("one", "seven"):
                    out = row["groups"][label]
                    tag = "drop." + label
                    y = loss(z, tag)
                    a, b = z[tag], z["15"]
                    assert y.mean(0).tolist() == out["loss"]
                    valid = (
                        eligible
                        and kept(f, tag, other)
                        and kept(f, "15", other)
                        and all(
                            frame[q]["controls"][k]["remove"][tag]["group"]["matched"]
                            for q in ("last", "first")
                        )
                    )
                    assert out["valid"] == valid
                    assert out["selective"] == (
                        valid
                        and all(
                            out["tests"][name]["pass"]
                            for name in ("loss.more", *out["controls"])
                        )
                    )
                    transitions(out["recovery"], a, b)
                    rein = z["keep." + label]
                    transitions(out["reinsertion"], z["value"], rein)
                    both(out, "loss", y[:, 1])
                    one(out, "first", y[:, 1], loss(f, tag)[:, 1])
                    for side in (".plus", ".minus"):
                        one(
                            out,
                            "input" + side,
                            y[:, 1],
                            loss(load(last, k + side), tag)[:, 1],
                        )
                        one(out, "write" + side, y[:, 1], loss(z, tag + side)[:, 1])
                    if label == "one":
                        one(out, "other", y[:, 1], loss(z, "drop.other")[:, 1])
                    if i >= 8:
                        both(out, "BD", y[:, 1], loss(load(bd), tag)[:, 1])
                    both(out, "difference", y[:, 1], y[:, 0])
                    both(out, "reversal", a[2, :, 1], b[2, :, 1])
                    both(out, "correct", b[1, :, 1], a[1, :, 1])
                    both(out, "alone", rein[0, :, 1], z["value"][0, :, 1])
                for name, table in (
                    (
                        "others_native",
                        ("value", "keep.one", "keep.seven", "keep.eight"),
                    ),
                    ("others_changed", ("drop.eight", "drop.seven", "drop.one", "15")),
                    ("operands", ("drop.one", "clamp.up", "clamp.gate", "15")),
                ):
                    contrast(row["factorial"][name], [z[q][0] for q in table])
            a = np.array([z["15"] for z in matrix])
            b = np.array([z["drop.one"] for z in matrix])
            for field, values in (
                ("initial", a[:, 0]),
                ("removed", b[:, 0]),
                ("loss", (a - b)[:, 0]),
                ("lead_loss", (a - b)[:, 3]),
            ):
                contrast(book["paths"][field], values)
            x = a[[0, 3], 0, :, 1]
            z = b[[0, 3], 0, :, 1]
            avg = x.mean(0)
            delta = x - z
            diag = book["margins"]
            for label, val in (
                ("change", delta),
                ("before", x),
                ("after", z),
                ("rival", b[[0, 3], 2, :, 1]),
                ("fixed", delta > 1.5),
                ("average", (avg > 0) & (delta > avg)),
            ):
                both(diag, label, val[1], val[0])
            native = np.array([v[5] for v in last[1::2]])
            for label, sel in (
                ("native", native),
                ("matched", native & (abs(x[1] - x[0]) <= 0.25)),
            ):
                stat = diag[label]
                assert stat["count"] == sel.sum() and stat["enough"] == (
                    sel.sum() >= 24
                )
                assert (
                    stat["lost"]
                    == ((a[[0, 3], 1, :, 1] * b[[0, 3], 2, :, 1])[:, sel])
                    .sum(1)
                    .tolist()
                )
                assert stat["rival"] == b[[0, 3], 2, :, 1][:, sel].sum(1).tolist()
                assert stat["fixed"] == (delta[:, sel] > 1.5).sum(1).tolist()
                assert (
                    stat["average"]
                    == (((avg > 0) & (delta > avg))[:, sel]).sum(1).tolist()
                )
    assert n == rec["count"] == 12448
