"""Reconstruct the paired tests from original worker rows without the report reader."""

import hashlib
import json
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_beech as p

pytestmark = pytest.mark.skipif(
    not (p.ROOT / "pivot-beech.json").exists()
    and not any((p.ROOT / "pivot-469").glob("beech-*.json")),
    reason="Local Qwen4 measurements required",
)
NAMES = ["S", "C", "CA", "margin", "win"]


@lru_cache(maxsize=256)
def tail(n, k):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2**n


def record(v):
    a, b = int(sum(v > 0)), int(sum(v < 0))
    blocks = [
        sum(int(x > 0) - int(x < 0) for x in v[j : j + 24]) for j in (0, 24, 48, 72)
    ]
    prob = tail(a + b, a)
    return {
        "for": a,
        "against": b,
        "blocks": blocks,
        "p": prob,
        "pass": prob < 0.025 / 65536 and min(blocks) > 0,
    }


def compare(rec, value, controls):
    # Explicit two-column sums and BLAS may differ by a few ULPs.
    # Votes, exact probabilities, blocks and every decision below remain exact.
    bound = 16 * np.finfo(float).eps * max(1.0, float(np.abs(value).max()))
    assert abs(rec["mean"] - float(value.mean())) <= bound
    assert set(rec["tests"]) == {
        s + "." + k for s in ("pos", "neg") for k in ("zero", *controls)
    }
    for label, vec in (("pos", value), ("neg", -value)):
        ok = rec["valid"]
        for name, u in {"zero": 0, **controls}.items():
            observed = record(vec - abs(u))
            assert rec["tests"][label + "." + name] == observed
            ok = ok and observed["pass"]
        assert ok == rec["verdict"][label]
    return len(rec["tests"])


def outcome(y, correct_id):
    a, _, c, _, f, first, second, v, w, protected, plus, minus = y
    intended = c if correct_id == 34 else f
    rival = max(
        [
            -np.inf if correct_id == 34 else c,
            -np.inf if first == correct_id else v,
            -np.inf if second == correct_id else w,
        ]
    )
    return (
        c - protected,
        c,
        c - a,
        intended - rival,
        float(intended > rival),
        c - plus,
        c - minus,
    )


def extract(rows, k, columns):
    def values(*keys):
        data = []
        for row, j, answer in rows:
            cell = row
            for key in keys:
                cell = cell[key]
            data.append(outcome(cell[j], answer))
        return np.asarray(data).T

    base = values("native")
    root = ("changes", k)
    grid = (*root, "grid")
    terms = {a: values(*grid, a, "logits") for a in ("58", "82", "pair", "all", "omit")}
    effects = {k: terms[k] - base for k in ("58", "82", "pair")}
    effects.update(
        remove=terms["all"] - terms["omit"],
        interaction=terms["pair"] + base - terms["82"] - terms["58"],
        foreign=values("foreign", k, "logits") - base,
    )
    rotated = {q: [] for q in effects}
    if k.startswith("pulse"):
        effects["repair"] = values(*root, "repair", "logits") - values(*root, "live")
        rotated["repair"] = []
    if k in p.DOSES:
        for key in ("58", "82", "pair", "foreign", "repair"):
            if key not in effects:
                continue
            src = (*grid, key) if key in ("58", "82", "pair") else ("foreign", k)
            before = base
            if key == "repair":
                src = (*root, "repair")
                before = values(*root, "live")
            rotated[key] = [
                values(*src, "rotated", q) - before for q in ("plus", "minus")
            ]
    terms = {}
    diff = np.array(
        [
            np.array(row["changes"][k]["operands"][j]) - row["operands"][j]
            for row, j, _ in rows
        ]
    )
    transferred = np.array([row["foreign"][k]["realized"][j] for row, j, _ in rows])
    for idx, channel in enumerate(("58", "82")):
        for h, field in enumerate(("act", "up", "product")):
            terms[channel + "." + field] = diff[:, idx, h]
    for idx, name in enumerate(("C", "S")):
        for n, channel in enumerate(("58", "82")):
            terms[channel + ".ideal." + name] = diff[:, n, 2] * columns[n][idx]
        terms["pair.ideal." + name] = (
            terms["58.ideal." + name] + terms["82.ideal." + name]
        )
        terms["foreign.ideal." + name] = sum(
            transferred[:, n] * columns[n][idx] for n in (0, 1)
        )
    return effects, rotated, terms


def check_metrics(entries, triple, rotations=()):
    target, pos, neg = triple
    total = 0
    for j, key in enumerate(NAMES):
        rivals = {"up.plus": pos[j], "up.minus": neg[j]}
        if j == 0:
            rivals.update({"row.plus": target[5], "row.minus": target[6]})
        if rotations:
            rivals.update(
                {"write.plus": rotations[0][j], "write.minus": rotations[1][j]}
            )
        total += compare(entries[key], target[j], rivals)
    return total


def test_independent_replay_of_worker_rows_and_every_paired_tail():
    report = json.loads((p.ROOT / "pivot-beech.json").read_bytes())
    workers = []
    for j in range(3):
        k = f"pivot-469/beech-{j}.json"
        raw = (p.ROOT / k).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == report["hashes"][k]
        item = json.loads(raw)
        assert item["tokens"] == report["tokens"][j] and item["spec"] == p.spec()
        workers.append(item["rows"])
    count = 0
    for i in range(0, 24, 2):
        tag = ".".join((p.PANELS[i // 8], *p.FRAMES[i % 8][:2]))
        frame = report["frames"][tag]
        effects = []
        for j, cue in enumerate(("first", "last")):
            rows = []
            start = i // 8 * 96
            for n, pair in enumerate(p.pairs()[start : start + 96]):
                side = int(pair[1].endswith("C"))
                assert pair[side][-1] == "C"
                rows.append(
                    (
                        workers[n % 3][i + j],
                        2 * (n // 3) + side,
                        ord(pair[side][-1 if j else 0]) - 33,
                    )
                )
            current = frame["cues"][cue]
            cells = {q: extract(rows, q, report["columns"]) for q in p.SOURCES}
            for k, arm in current["arms"].items():
                triplet = [cells[k + s] for s in ("", ".plus", ".minus")]
                for field in arm["effects"]:
                    count += check_metrics(
                        arm["effects"][field],
                        [r[0][field] for r in triplet],
                        triplet[0][1][field],
                    )
                for field, v in triplet[0][2].items():
                    count += compare(
                        arm["stages"][field],
                        v,
                        {"plus": triplet[1][2][field], "minus": triplet[2][2][field]},
                    )
            for key, info in current["doses"].items():
                a, b = key.split("_")
                count += check_metrics(
                    info,
                    [
                        cells[a + s][0]["pair"] - cells[b + s][0]["pair"]
                        for s in ("", ".plus", ".minus")
                    ],
                )
            effects.append({q: cells[q][0] for q in cells})
        for k, parts in frame["split"].items():
            donors, hosts, interactions = [], [], []
            for suffix in ("", ".plus", ".minus"):
                f, l = [item[k + suffix] for item in effects]
                donors.append(
                    (f["pair"] + l["foreign"] - l["pair"] - f["foreign"]) * 0.5
                )
                hosts.append(
                    (f["pair"] + f["foreign"] - l["pair"] - l["foreign"]) * 0.5
                )
                interactions.append(f["pair"] + l["pair"] - f["foreign"] - l["foreign"])
            for key, values in (
                ("donor", donors),
                ("host", hosts),
                ("interaction", interactions),
            ):
                count += check_metrics(parts[key], values)
            for n, name in enumerate(NAMES):
                count += compare(
                    parts["donor_over_host"][name], donors[0][n], {"host": hosts[0][n]}
                )
                count += compare(
                    parts["host_over_donor"][name], hosts[0][n], {"donor": donors[0][n]}
                )
    assert count == 45888 == report["count"]
