"""Rebuild directed token effects, mixed grids, decoder edits and exact tests by stem."""

import json
from itertools import permutations

import numpy as np
from test_cale_pivot_strand_audit import audit_sign

from experiments.cale import pivot_aspen as p

TOKENS = [
    "9f467bb2d01f97c1e6ee38bd7c1846a56272fc2f29a3ef8f92bbbd7f5e1b3d7b",
    "9ea270416c92438c80724c248c837b039be60878025c96f871235ca9206c28ca",
    "3632ac41d65ba5303c5b709363f6097da74ae703054c0cff69456b8942aa3c05",
]
METRICS = ("suppressA", "raiseC", "gap")


class Trials:
    def __init__(self, raw, i):
        panel = p.PANELS[i // 8]
        start = i // 8 * 96
        self.rows = []
        for n, words in enumerate(p.pairs()[start : start + 96]):
            for j, ch in enumerate(panel):
                idx = 2 * (n // 3) + int(words[0][-1] != ch)
                assert words[idx % 2][-1] == ch
                trial = raw[n % 3]["rows"][i]
                target = ord(ch if i % 2 else words[idx % 2][0]) - 33
                top = trial["scores"][p.NATIVE]
                ok = (
                    top["top"][idx][0] == target
                    and top["values"][idx][0] > top["values"][idx][1]
                )
                self.rows.append((trial, idx, target, ord(panel[1 - j]) - 33, ok))
        self.target, self.alt, self.ok = (
            np.array(x).reshape(96, 2) for x in list(zip(*self.rows, strict=True))[2:]
        )

    def look(self, f):
        scores = np.array([f(row)[idx] for row, idx, *_ in self.rows]).reshape(
            96, 2, -1
        )
        assert (scores[..., -2] >= scores[..., -1]).all()
        return scores

    def arm(self, k, name):
        return self.look(lambda row: row["cross"][k][name])

    def grid(self, scene, mode):
        n = 64 if mode == "parts" else 16
        return np.stack(
            [self.look(lambda row, j=j: row["paths"][scene][mode][j]) for j in range(n)]
        )

    def decoder(self, k, q):
        if q != "untouched":
            return self.look(lambda row: row["readout"][k][q])
        if k in ("direct", "fixed"):
            s = "natural" if k == "direct" else "fixed"
            return self.look(lambda row: row["paths"][s]["full"][-1])
        return self.arm(p.NATIVE, "base") if k == "native" else self.arm("core", k)

    def contrast(self, k, q):
        left, right = {
            "fixed": ("neg", "pos"),
            "natural": ("base", "drop"),
            "orth": ("orth.neg", "orth.pos"),
        }[q]
        return self.arm(k, left)[..., :26] - self.arm(k, right)[..., :26]


def winners(x):
    return np.where(x[..., -2] == x[..., -1], -1, x[..., -4])


def effects(x):
    return np.stack([-x[..., 0], x[..., 2], x[..., 2] - x[..., 0]], axis=-1)


def allocate(x, names):
    table = {k: np.zeros_like(x[0]) for k in names}
    count = 0
    for order in permutations(range(len(names))):
        mask = 0
        for index in order:
            nxt = mask | (1 << index)
            table[names[index]] += x[nxt] - x[mask]
            mask = nxt
        count += 1
    assert np.array_equal(sum(table.values()), count * (x[-1] - x[0]))
    return table, count


def test_recompute_all_449_to_452_comparisons():
    raw = [
        json.loads((p.ROOT / f"pivot-449/aspen-{j}.json").read_bytes())
        for j in range(3)
    ]
    rec = json.loads((p.ROOT / "pivot-aspen.json").read_bytes())
    assert rec["tokens"] == TOKENS == [v["tokens"] for v in raw]
    total = 0

    def verify(z, key, x):
        nonlocal total
        for j in range(2):
            for label, sign in (("more", 1), ("less", -1)):
                u = x[:, j] * sign
                audit_sign(z["tests"][f"{key}.{j}." + label], u > 0, u < 0, 16384)
                total += 1

    def movement(data, k, last, first):
        for label, summary in data["arms"].items():
            x = last.arm(k, label)
            assert x[..., :4].mean(0).tolist() == summary["letters"]
            assert ((winners(x) == last.target) & last.ok).sum(0).tolist() == summary[
                "C"
            ]
        if k != p.NATIVE:
            peer = (
                last.alt
                if k in ("core", "bd")
                else last.target ^ (1 if k == "parallel" else 3)
            )
            risk = last.ok & (winners(last.arm(k, "drop")) == peer)
            assert data["risk"] == risk.sum(0).tolist()
            assert (
                data["recovery"]
                == (risk & (winners(last.arm(k, "base")) == last.target))
                .sum(0)
                .tolist()
            )
        for label in ("fixed",) if k == p.NATIVE else ("fixed", "natural"):
            x = last.contrast(k, label)
            s = data[label]
            assert s["letters"] == x.mean(0).tolist()
            diff = effects(x)
            expected = effects(first.contrast(k, label))
            center = x[..., 4:].sum(-1)
            centered = [center - 22 * x[..., 0], 22 * x[..., 2] - center]
            assert np.allclose(s["centered"], np.stack(centered, -1).mean(0) / 22)
            controls = {}
            if label == "fixed" and k in (p.NATIVE, "core"):
                controls["orth"] = effects(last.contrast(k, "orth"))
            if k == "core" and label == "natural":
                controls = {
                    tag: effects(last.contrast(k + "." + tag, label))
                    for tag in ("plus", "minus")
                }
            for i, name in enumerate(METRICS):
                v = diff[..., i]
                verify(s, name, v)
                verify(s, name + ".first", v - expected[..., i])
                tags = [name]
                if i < 2:
                    verify(s, name + ".center", centered[i])
                    tags.append(name + ".center")
                for key, u in controls.items():
                    verify(s, name + "." + key, v - abs(u[..., i]))
                    tags.append(name + "." + key)
                assert s["qualified"][name] == [
                    s["valid"]
                    and all(s["tests"][t + f".{j}.more"]["pass"] for t in tags)
                    for j in (0, 1)
                ]
            verify(s, "dominance", diff[..., 0] - diff[..., 1])

    def path(z, scene, mode, last, first):
        names = ["s0", "s1", "s2", "s3"] + ([] if mode == "full" else ["rms", "gate"])
        grid = last.grid(scene, mode)
        a, n = allocate(effects(grid), names)
        b, _ = allocate(effects(first.grid(scene, mode)), names)
        assert n == (24 if mode == "full" else 720)
        for key in names:
            assert np.allclose(z["effects"][key]["value"], a[key].mean(0) / n)
            for j, field in enumerate(METRICS):
                verify(z, key + "." + field, a[key][..., j])
                verify(z, key + "." + field + ".first", a[key][..., j] - b[key][..., j])
        for i in range(4):
            for j in range(i):
                verify(z, f"s{i}-s{j}", a[f"s{i}"][..., 2] - a[f"s{j}"][..., 2])
        chosen = winners(grid)
        eligible = last.ok & (chosen[0] == last.alt)
        assert (
            z["restored"] == ((chosen == last.target) & eligible).sum(axis=1).T.tolist()
        )
        assert (
            z["correct"] == ((chosen == last.target) & last.ok).sum(axis=1).T.tolist()
        )

    def readout(z, last, first):
        for mode in ("A", "C", "joint", "plus", "minus"):
            for j, v in enumerate((last, first)):
                y = winners(v.decoder("native", mode))
                assert (
                    z["native"][mode]["correct"][j]
                    == (v.ok & (y == v.target)).sum(0).tolist()
                )
        for tag, low, high in (
            ("natural", "drop", "base"),
            ("direct", "drop", "direct"),
            ("fixed", "pos", "neg"),
            ("fixed_direct", "pos", "fixed"),
        ):
            values = {}
            for mode in ("untouched", "A", "C", "joint", "plus", "minus"):
                t = effects(last.decoder(high, mode)) - effects(last.decoder(low, mode))
                values[mode] = t
                assert z["effects"][tag]["values"][mode] == t.mean(0).tolist()
            x = values["untouched"] - values["joint"]
            for j, name in enumerate(METRICS):
                verify(z, tag + "." + name, x[..., j])
                for side in ("plus", "minus"):
                    verify(
                        z,
                        tag + "." + name + "." + side,
                        x[..., j] - abs((values["untouched"] - values[side])[..., j]),
                    )

    for i in range(1, 24, 2):
        last, first = Trials(raw, i), Trials(raw, i - 1)
        frame = rec["frames"][".".join((p.GROUPS[i // 8], *p.FRAMES[i % 8][:2]))]
        for k, z in frame["movements"].items():
            movement(z, k, last, first)
        for scene in ("fixed", "natural"):
            for mode in ("full", "parts"):
                path(frame["transmission"][scene][mode], scene, mode, last, first)
        readout(frame["decoder"], last, first)
    assert total == rec["count"] == 12528
