"""Replay by token and list, enumerate all factorial orders, verify every exact test."""

import json
from itertools import permutations

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_maple as p

TOKENS = [
    "df2ca2c756aed0ecca9325fef4a8c2feda0a8af65d4f91637308835517e157f2",
    "6bf4af76cca18e6f2235e5eec64878d5f0f5093f4435a5a81fe18b82a2bf9d70",
    "e9631d46fd07d9ed8b1164f222273af02c62aea99bbc312966af055886396430",
]


class Reader:
    def __init__(self, raw, index):
        x, y = (ord(c) - 33 for c in p.PANELS[index // 8])
        self.rows = []
        self.correct = np.zeros((96, 2), int)
        offset = index // 8 * 96
        for n, words in enumerate(p.pairs()[offset : offset + 96]):
            row = raw[n % 3]["rows"][index]
            for j, end in enumerate((x, y)):
                i = 2 * (n // 3) + int(ord(words[0][-1]) - 33 != end)
                word = words[i % 2]
                assert ord(word[-1]) - 33 == end
                target = end if index % 2 else ord(word[0]) - 33
                alt = x if j else y
                base = row["scores"]["native.clean"]
                a, b = base["values"][i]
                self.correct[n, j] = a > b and base["top"][i][0] == target
                self.rows.append((row, i, target, alt, bool(self.correct[n, j])))

    def read(self, f):
        ans = []
        for row, i, target, alt, ok in self.rows:
            x, y, _, top, second, a, b = f(row)[i]
            assert a >= b and top != second
            ans.append(
                (
                    y - x,
                    int(ok and top == target and a > b),
                    int(ok and top == alt and a > b),
                )
            )
        z = np.reshape(ans, (96, 2, 3)).transpose(2, 0, 1).copy()
        z[0, :, 0] *= -1
        return z

    def arm(self, k, q):
        return self.read(lambda row: row["cross"][k][q])

    def split(self, k, q, m):
        return self.read(lambda row: row["split"][k][q][m])

    def message(self, k, m):
        return self.read(lambda row: row["messages"][k][m])

    def margin(self, k, target, path, side, j):
        return self.read(lambda row: row["margins"][k][target][path]["scores"][side][j])

    def value(self, k):
        return np.array([r["values"][k][i] for r, i, *_ in self.rows]).reshape(96, 2)


def from_orders(grid, bits):
    total = {k: np.zeros_like(grid[0]) for k in bits}
    for order in permutations(bits):
        mask = 0
        for k in order:
            i = mask + bits[k]
            total[k] += grid[i] - grid[mask]
            mask = i
    return total


def test_all_signed_and_path_effects_from_raw():
    raw = [
        json.loads((p.ROOT / f"pivot-445/maple-{j}.json").read_bytes())
        for j in range(3)
    ]
    rec = json.loads((p.ROOT / "pivot-maple.json").read_bytes())
    assert rec["tokens"] == TOKENS == [z["tokens"] for z in raw]
    count = 0

    def one(obj, name, x):
        nonlocal count
        assert x.shape == (96,)
        audit_sign(obj["tests"][name], x > 0, x < 0, 16384)
        count += 1

    def both(obj, name, x):
        one(obj, name + ".more", x)
        one(obj, name + ".less", -x)

    def fixed(z, k, last, first):
        def diff(rd, mode, a, b):
            t = rd.arm(k, mode + "." + a)[0] - rd.arm(k, mode + "." + b)[0]
            return t * np.array([-1, 1])

        for key, a, b in (
            ("three", "3.neg", "3.pos"),
            ("ten", "10.neg", "10.pos"),
            ("negative", "10.neg", "3.neg"),
            ("positive", "3.pos", "10.pos"),
        ):
            v = diff(last, "real", a, b)
            u = diff(last, "orth", a, b)
            f = diff(first, "real", a, b)
            both(z, key, v[:, 1])
            one(z, key + ".orth", v[:, 1] - abs(u[:, 1]))
            both(z, key + ".label", v[:, 1] - v[:, 0])
            both(z, key + ".first", v[:, 1] - f[:, 1])
            assert z["effects"][key]["YminusX"] == v.mean(0).tolist()
            assert z["verdict"][key] == (
                z["valid"]
                and z["tests"][key + ".more"]["pass"]
                and z["tests"][key + ".orth"]["pass"]
            )
        for j in (0, 1):
            both(
                z,
                "invert." + str(j),
                last.arm(k, "invert")[0, :, j] - last.arm(k, "base")[0, :, j],
            )
        for name, rd in (("last", last), ("first", first)):
            for q in p.arms(k):
                v = rd.arm(k, q)
                assert v[0].mean(0).tolist() == z[name][q]["gap"]
                assert (
                    v[1].sum(0).tolist() == z[name][q]["C"]
                    and v[2].sum(0).tolist() == z[name][q]["T"]
                )

    def factors(z, k, last, first):
        a, b, c, e = [last.arm(k, q) for q in ("drop", "base", "sign", "size")]
        total = b - a
        flip = (last.value(p.NATIVE) * last.value(k) < 0) & (last.correct == 1)
        assert z["sign_changes"] == flip.sum(0).tolist()
        assert z["within"]["base"] == (flip * b[1]).sum(0).tolist()
        assert z["restoration"]["restored"] == (a[2] * b[1]).sum(0).tolist()
        for name, v in {
            "total": total,
            "sign": (total + c - e) / 2,
            "size": (total - c + e) / 2,
            "difference": c - e,
            "interaction": b + a - c - e,
            "sign_at_start": c - a,
            "sign_at_end": b - e,
            "size_at_start": e - a,
            "size_at_end": b - c,
        }.items():
            both(z, name, v[0, :, 1])
            assert z["effects"][name] == v[0].mean(0).tolist()
        for name, rd, key in (
            ("first", first, k),
            ("plus", last, k + ".plus"),
            ("minus", last, k + ".minus"),
        ):
            both(z, name, (total - rd.arm(key, "base") + rd.arm(key, "drop"))[0, :, 1])
        both(z, "returns", total[1, :, 1])
        both(z, "flips", -total[2, :, 1])

    def paths(z, k, last, first):
        for name in ("base", "drop", "loss", "messages"):

            def grid(rd, name=name):
                if name == "messages":
                    return np.stack([rd.message(k, i)[0] for i in range(32)])

                def read(s):
                    return np.stack([rd.split(k, s, i)[0] for i in range(16)])

                return read("base") - read("drop") if name == "loss" else read(name)

            bits = p.MESSAGES if name == "messages" else p.SPLIT
            x, y = grid(last), grid(first)
            a, b = from_orders(x, bits), from_orders(y, bits)
            for label, bit in bits.items():
                lo = x[bit] - x[0]
                hi = x[-1] - x[-1 - bit]
                q = z[name]
                assert np.allclose(
                    q["effects"][label]["value"],
                    a[label].mean(0) / (120 if name == "messages" else 24),
                )
                both(q, label, a[label][:, 1])
                both(q, label + ".first", (a[label] - b[label])[:, 1])
                for tag, v in (("alone", lo), ("last", hi), ("difference", hi - lo)):
                    both(q, label + "." + tag, v[:, 1])
        for j in range(32):
            assert (
                z["returns"][j]["restored"]
                == (last.message(k, 0)[2] * last.message(k, j)[1]).sum(0).tolist()
            )

    def margins(z, k, last):
        ok = last.correct[:, 1] == 1

        def compare(data, rows, target=None):
            start = np.stack([x[0, :, 1] for x, y in rows])
            loss = np.stack([x[0, :, 1] - y[0, :, 1] for x, y in rows])
            lost = np.stack([x[1, :, 1] * y[2, :, 1] for x, y in rows])
            support = (abs(start[0] - start[1]) <= 0.25) & ok
            if target is not None:
                support &= np.max(abs(start - float(target)), axis=0) <= 0.25
            for label, mask in (("all", ok), ("supported", support)):
                assert data[label]["n"] == mask.sum()
                assert data[label]["lost"] == lost[:, mask].sum(1).tolist()
            return loss[1] - loss[0], lost[1] - lost[0]

        raw0 = compare(
            z["raw"], [[last.split(k, q, m) for q in ("base", "drop")] for m in (0, 15)]
        )
        for label, u in zip(("loss", "flips"), raw0, strict=True):
            both(z, "raw." + label, u)
        for t in ("1.5", "3.0"):
            vals = {}
            for d in ("match", "plus", "minus"):
                rows = [
                    [last.margin(k, t, path, d, j) for j in (0, 1)]
                    for path in ("held", "live")
                ]
                vals[d] = compare(z[t][d], rows, t)
            for n, label in enumerate(("loss", "flips")):
                h = vals["match"][n]
                both(z, t + "." + label, h)
                for tag, q in (
                    ("raw", raw0),
                    ("plus", vals["plus"]),
                    ("minus", vals["minus"]),
                ):
                    both(z, t + "." + label + "." + tag, h - q[n])

    for i in range(1, 24, 2):
        frame = rec["frames"][".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))]
        last, first = Reader(raw, i), Reader(raw, i - 1)
        assert frame["original"] == [q.correct.sum(0).tolist() for q in (last, first)]
        for k in p.CONTEXTS:
            fixed(frame["fixed"][k], k, last, first)
        for k in p.LEVELS:
            z = frame["swap"][k]
            factors(z["factors"], k, last, first)
            paths(z["paths"], k, last, first)
            margins(z["margin"], k, last)
    assert count == rec["count"] == 6768
