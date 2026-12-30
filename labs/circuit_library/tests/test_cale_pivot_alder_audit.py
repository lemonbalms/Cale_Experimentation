"""Rebuild contrasts from raw rows, using direct pair lookup and 120 paths."""

import hashlib
import itertools
import json
from functools import lru_cache
from math import comb
from unittest.mock import patch

import numpy as np
import test_cale_pivot_oak_audit as audit

from experiments.cale import pivot_alder as p

TOKENS = [
    [
        "c0d44c3a9d1a2f8a5cbf64dc7740b0b33a0c65bd258805a3bb960475a255ae58",
        "90d84f58f8063e0104152d5feda798c7da9447cc3f79acba8b0b74b96b098ca7",
        "172a9ce4c8b012712af5011f717936ee129ea9cd24a54ba932db2eae7a097244",
    ],
    [
        "42e11de2194f97eba65a84e72e88b965327925ec156531164c08d03bc28675f2",
        "a8f80ed48258afcb111d5675ed43aac464230f85b8079d7e371d52398bcd60e4",
        "76a6796bcf4793926d849bb84e9fece2240fb7ba1616170cc9ede9f67e4ca426",
    ],
    [
        "3ca722664d01d26f7784dbbfd06c1adf9f35224cfb176ac00bb53e5fcfbde65b",
        "4e612558158e1df0edf91e4052dceacca3ce2e1cee51e6e7b86fc58bc3b4463d",
        "9eefea01d79fde4d3e87add5084f5a41454f19396a55eb328adcbc010d982d05",
    ],
    [
        "1bc2e3a7f2edeb877600cd4132a58e981fb90fb5acdbfe5df74d6960cbf8d495",
        "f68d8a599fa570bd242329697d472309b2481f6019074ae939159d822ca83843",
        "77d6009cb11409d56f96075cc1eb8f3196b63af97a7062ab46f6e18df3d86a93",
    ],
]


@lru_cache(maxsize=10000)
def direct(n, count):
    return sum(comb(n, k) for k in range(count, n + 1)) / 2**n


def signed(rec, a, b, family=16384):
    d = a.astype(int) - b.astype(int)
    yes, no = int((d > 0).sum()), int((d < 0).sum())
    blocks = [int(x.sum()) for x in np.split(d, 4)]
    prob = direct(yes + no, yes)
    assert rec == {
        "for": yes,
        "against": no,
        "blocks": blocks,
        "p": prob,
        "pass": min(blocks) > 0 and prob < 0.025 / family,
    }


def select(batch, b, g, i, j):
    panel = p.PANELS[g] if b == 0 else "AC"
    for n, (x, y) in enumerate(p.layout(b)[g * 96 : g * 96 + 96]):
        offset = int(x[-1] != panel[j])
        w = (x, y)[offset]
        assert w[-1] == panel[j]
        yield (
            batch[n % 3]["rows"][g * 8 + i],
            2 * (n // 3) + offset,
            ord(w[-1 if i % 2 else 0]) - 33,
        )


class Trial(audit.Trials):
    def __init__(self, raw, g, i, j):
        self.alt = ord(p.PANELS[g][1 - j]) - 33
        self.records = []
        answers = []
        groups = [(0, g)]
        if g == 1:
            groups.extend(itertools.product((1, 2, 3), range(3)))
        for b, h in groups:
            for row, n, truth in select(raw[b], b, h, i, j):
                self.records.append((row, n))
                answers.append(truth)
        self.answers = np.array(answers)
        self.ok = self.winner(p.NATIVE, "native") == self.answers
        assert len(self.ok) == (960 if g == 1 else 96)


def independent(cube, live):
    names = ("carry", "shared", "experts", "attention", "mlp")
    result = {"shapley": {q: np.zeros_like(cube[0]) for q in names}}
    for order in itertools.permutations(range(5)):
        mask = 0
        for j in order:
            new = mask + 2**j
            result["shapley"][names[j]] += cube[new] - cube[mask]
            mask = new
    for kind, data in (("held", cube), ("replay", live)):
        result[kind] = {}
        for label, bits in zip((*names[:3], "mlp38"), (1, 2, 4, 6), strict=True):
            result[kind][label + ".alone"] = data[bits] - data[0]
            result[kind][label + ".last"] = data[7] - data[7 - bits]
    return result


def verify_paths(batch, g, i, k, path):
    trials = list(select(batch, 0, g, i, 1))
    results = {}
    for arm in (k, k + ".plus", k + ".minus"):

        def grid(name, num, arm=arm):
            values = np.array(
                [
                    [row["factor"][arm][name][idx][n] for row, n, _ in trials]
                    for idx in range(num)
                ]
            )
            if arm == k:
                truth = np.array([t for _, _, t in trials])
                for label, col in (
                    ("original", 2),
                    ("protected", 9),
                    ("plus", 10),
                    ("minus", 11),
                ):
                    c = values[:, :, col]
                    h, l = values[:, :, 7], values[:, :, 8]
                    yes = np.where(
                        c > h, 34, np.where((c < h) & (h > l), values[:, :, 5], -1)
                    )
                    item = path["states"][name][label]
                    assert item["wins"][1] == (yes == truth).sum(axis=1).tolist()
                    assert item["ties"][1] == (yes < 0).sum(axis=1).tolist()
                    assert item["C"][1] == c.mean(1).tolist()
            return values[:, :, 2:3] - values[:, :, 9:]

        cube, live = grid("frozen", 32), grid("recomputed", 9)
        assert (cube[31] == live[7]).all() and (cube[0] == live[0]).all()
        results[arm] = independent(cube, live)
        for name, arr in (
            ("drop", cube[-1]),
            ("corrected", cube[-1] - cube[0]),
            ("only404", live[8] - live[0]),
        ):
            assert path["impacts"][arm]["detail"][name][1] == arr.mean(0).tolist()
    seen = set()

    def test(label, z):
        assert label not in seen
        signed(path["tests"][label], z > 0, z < 0)
        seen.add(label)
        return path["tests"][label]["pass"]

    for kind, table in results[k].items():
        for name, x in table.items():
            ref = kind + "." + name
            for arm, values in results.items():
                y = values[kind][name]
                assert np.allclose(
                    path["impacts"][arm][kind][name][1],
                    y.mean(0) / (120 if kind == "shapley" else 1),
                    atol=1e-12,
                    rtol=0,
                )
            for direction, sign in (("negative", -1), ("positive", 1)):
                controls = [("zero", 0)]
                for col, side in enumerate(("plus", "minus"), 1):
                    controls.extend(
                        [
                            ("up." + side, results[k + "." + side][kind][name][:, 0]),
                            ("row." + side, x[:, col]),
                        ]
                    )
                checks = [
                    test(f"{ref}.{direction}.{label}", sign * x[:, 0] - abs(control))
                    for label, control in controls
                ]
                assert path["verdict"][ref][direction] == (
                    path["eligible"] and all(checks)
                )
            if kind == "shapley":
                for other, z in table.items():
                    if other != name:
                        test(ref + ".over." + other, x[:, 0] - z[:, 0])
    assert seen == path["tests"].keys()
    return len(seen)


def test_confirm_full_inventory_with_independent_lookup():
    report = json.loads((p.ROOT / "pivot-alder.json").read_bytes())
    raw = []
    for b, key in enumerate(p.KEYS):
        meta = report["meta"][b]
        assert meta["tokens"] == TOKENS[b]
        assert (
            hashlib.sha256(
                (json.dumps(meta["calibration"], indent=2) + "\n").encode()
            ).hexdigest()
            == p.CAL
        )
        jobs = []
        for j in range(3):
            path = f"pivot-{457 + b}/{key}-{j}.json"
            source = (p.ROOT / path).read_bytes()
            assert hashlib.sha256(source).hexdigest() == meta["hashes"][path]
            job = json.loads(source)
            assert job["tokens"] == TOKENS[b][j]
            jobs.append(job)
        raw.append(jobs)
    tests = 0
    for g, group in enumerate(("BD", "AC", "AC_BD")):
        for i in (1, 3, 5, 7):
            tag = ".".join((group, *p.FRAMES[i][:2]))
            frame = report["frames"][tag]
            for j in (0, 1):
                a, b = [Trial(raw, g, q, j) for q in (i, i - 1)]
                for k in p.SWAPS:
                    with patch.object(audit, "audit_sign", signed):
                        tests += audit.compare(a, b, k, frame["contrasts"][k][j])
                    rec = frame["readings"][k][0]["recovery"]
                    assert (
                        rec["risk"][j] == (a.ok & (a.winner(k, "drop") == a.alt)).sum()
                    )
                    for name in rec["original"]:
                        assert rec["original"][name][j] == a.back(k, name).sum()
                    for edit in rec["live_retained"]:
                        assert (
                            rec["live_retained"][edit][j]
                            == (a.back(k, "live") & a.back(k, "live", edit)).sum()
                        )
                for pos, trial in enumerate((a, b)):
                    for name, base in frame["baseline"][pos].items():
                        assert (
                            base["held"][j]
                            == (
                                trial.ok
                                & (
                                    trial.winner(p.NATIVE, "native", name)
                                    == trial.answers
                                )
                            ).sum()
                        )
                        assert (
                            base["mae"][j]
                            == abs(trial.raw(p.NATIVE, "native", name)).mean()
                        )
            for k in p.SWAPS:
                for pos, n in (("last", i), ("first", i - 1)):
                    tests += verify_paths(raw[0], g, n, k, report["paths"][tag][k][pos])
    assert report["count"] == tests == 16128
