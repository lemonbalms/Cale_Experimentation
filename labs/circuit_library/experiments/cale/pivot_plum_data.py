"""Validate natural outputs, frozen competitors, controls and all 16 masks."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_plum as p
from experiments.cale import pivot_teak_data as prev
from experiments.cale.causal_stats import check

TOKENS = [
    "75d7fa8d0dd9113863982a1c88e927cd1bea28958c2ec8ac6965f34fb5a5a98a",
    "b544aabd1dd28077fda5619c90290f017907f6b05a58dde82fe4b574ddb3809c",
    "b2f354eafe6c8561a067db2674181b38772736c96f48209a19637be9b14d5c38",
]
turns, numbers = prev.turns, prev.numbers
EDGES = p.PATHS + p.CUTS
LEVELS = {"actual": p.STAGES, "fp64": p.STAGES[: p.STAGES.index("shared")]}
MULTI = [m for m in range(1, 16) if m not in p.SINGLES]


def validate(row, i):
    check(
        set(row)
        == {
            "axis",
            "matrices",
            "down",
            "restored",
            "native",
            "rival",
            "routes",
            "scores",
        }
        and all(row[k] == v for k, v in prev.prior.FROZEN.items())
        and row["down"] == prev.ORIGINAL["down"]
        and tuple(row["scores"]) == p.ARMS
        and set(row["routes"]) == set(p.GROUPS),
        "frame inventory",
    )
    for v in row["scores"].values():
        turns.base.r.screen.validate(v)
    h = row["routes"]["one"]
    for panel in row["routes"].values():
        check(
            set(panel) == {"scores", "controls", "geometry"}
            and set(panel["scores"]) == {"host", *EDGES}
            and set(panel["controls"]) == set(EDGES)
            and set(panel["geometry"]) == set(LEVELS),
            "interventions",
        )
        for v in panel["controls"].values():
            check(set(v) == {"gram", *p.NULLS}, "controls")
            turns.validate_gram(v["gram"], (64,))
        for mode, layers in LEVELS.items():
            g = panel["geometry"][mode]
            check(set(g) == set(layers), "trace")
            for k in layers:
                v = numbers(g[k], (64, len(MULTI), 3))
                check((v >= 0).all(), "distance")
                if k in ("input", "normal"):
                    check(v[:, :, 1:].max() < 1e-10, "separable")
                if k in p.STAGES[:7]:
                    check(g[k] == h["geometry"][mode][k], "common input")
                if mode == "fp64":
                    check(not v[..., 2].any(), "no rounding")


def check_values(row, first, truth):
    native = numbers(row["native"], (64, 9))
    rival = numbers(row["rival"], (64,))
    check(
        np.array_equal(
            rival, np.where(native[:, 5] == truth, native[:, 6], native[:, 5])
        )
        and (rival != truth).all(),
        "frozen rival",
    )
    prior = np.where(native[:, 5] == truth, native[:, 8], native[:, 7])
    for route in row["routes"].values():
        root = numbers(route["scores"]["host"], (64, 10))
        check(
            np.array_equal(root[:, :9], native) and np.array_equal(root[:, 9], prior),
            "host scores",
        )
        rows = list(route["scores"].values())
        rows.extend(v[s] for v in route["controls"].values() for s in p.NULLS)
        raw = numbers(rows, (len(rows), 64, 10))
        prev.prior.prev.check_scores(raw[:, :, :9], first)
        rival_rank = np.where(
            raw[:, :, 5] == rival,
            raw[:, :, 7],
            np.where(raw[:, :, 6] == rival, raw[:, :, 8], raw[:, :, 9]),
        )
        check(
            np.array_equal(raw[:, :, 9], rival_rank)
            and (
                raw[:, :, 9]
                <= np.where(raw[:, :, 5] == rival, raw[:, :, 7], raw[:, :, 8])
            ).all(),
            "competitor score",
        )
        for j, tok in enumerate((32, 33, 34, 35, first)):
            check(
                ((rival != tok) | (raw[:, :, 9] == raw[:, :, j])).all(), "rival token"
            )


def load(
    root=p.ROOT, *, plan=p, key="plum", number=497, validator=validate, tokens=TOKENS
):
    jobs, hashes, fold = prev.ruler.load(
        root, plan, key, number, "lattice", validator, source_id=406, groups=4
    )
    ref = root / "pivot-larch.json"
    hashes[ref.name] = hashlib.sha256(ref.read_bytes()).hexdigest()
    check(
        hashes[ref.name] == p.old.old.old.old.old.old.old.old.REFERENCE, "38 reference"
    )
    weights = json.loads(ref.read_bytes())["weights"]
    for j, job in enumerate(jobs):
        source = root / f"pivot-{number}/{key}-{j}.json"
        check(json.loads(source.read_bytes())["tokens"] == tokens[j], "tokens")
        for i, row in enumerate(job):
            check(row["restored"] == weights, "38 restore")
            start = 96 * (i // 8)
            words = [
                w for pair in plan.pairs()[start + j : start + 96 : 3] for w in pair
            ]
            first = np.array([ord(w[0]) - 33 for w in words])
            truth = np.array([ord(w[-1 if i % 2 else 0]) - 33 for w in words])
            prev.prior.prev.verify_endpoint(
                row["native"], row["scores"][p.NATIVE], first
            )
            check_values(row, first, truth)
    return jobs, {
        "hashes": hashes,
        "fold": fold,
        "spec": plan.spec(),
        "tokens": tokens,
        "columns": {"AC": plan.columns(0), "BD": plan.columns(16)},
        **prev.prior.FROZEN,
        "down": prev.ORIGINAL["down"],
    }


def read(jobs, i, *path, plan=p):
    pieces = []
    for job in jobs:
        val = job[i]
        for key in path:
            val = val[key]
        pieces.append(np.asarray(val, dtype=float))
    raw = np.stack(pieces, axis=1).reshape(32, 2, 3, -1).transpose(0, 2, 1, 3)
    values = raw.reshape(96, 2, *pieces[0].shape[1:])
    start = i // 8 * 96
    flip = [a[-1] > b[-1] for a, b in plan.pairs()[start : start + 96]]
    values[flip] = values[flip, ::-1]
    return values


def context(jobs, i, group, *, plan=p, edges=EDGES):
    # This study has no initial screen. Read both target IDs from the
    # actual aligned words instead of inheriting an older panel offset.
    start = 96 * (i // 8)
    truth = np.array(
        [
            [ord(w[-1 if i % 2 else 0]) - 33 for w in sorted(pair)]
            for pair in plan.pairs()[start : start + 96]
        ]
    )
    expected = [ord(c) - 33 for c in plan.PANELS[i // 8][:2]]
    check(
        (truth == expected).all() if i % 2 else (truth[:, 0] == truth[:, 1]).all(),
        "target layout",
    )
    baseline = prev.prior.prev.eligibility(
        {"lead": prev.margin(read(jobs, i, "native", plan=plan), truth)}
    )
    controls = {
        k: turns.turns(
            read(jobs, i, "routes", group, "controls", k, "gram", plan=plan)
        )["group"]
        for k in edges
    }
    return truth, {"baseline": baseline, "controls": controls}


def metrics(raw, truth, letter):
    lead = prev.margin(raw, truth)
    unedited = np.where(raw[:, 5] == truth, raw[:, 8], raw[:, 7])
    frozen = lead + unedited - raw[:, 9]
    check((frozen >= lead - 1e-10).all(), "fixed vs best competitor")
    idx = ord(letter) - 65
    return np.stack(
        (raw[:, idx] - raw[:, idx ^ 2], frozen, lead, (lead > 0).astype(float)), 1
    )
