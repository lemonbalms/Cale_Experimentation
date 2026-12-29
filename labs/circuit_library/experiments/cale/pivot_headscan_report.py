"""Exploratory head ranking from paired interventions. Never pool repeated anchors."""

import json
import random
from collections import defaultdict

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import pivot_headscan as p
from experiments.cale import pivot_relay_report as rr
from experiments.cale.causal_stats import check


def decode(w, rec, block):
    rr.validate(rec, p.ARMS, tuple(p.replay_pairs(block, 39)))
    out = {}
    for i in range(0, 32, 4):
        z = rr.r.row(w, {k: v[2 * i : 2 * i + 8] for k, v in rec.items()})
        for j, tag in enumerate(p.ARMS[i : i + 4]):
            out[tag] = np.stack([z[key][j] for key in ("other", "target_gap", "swing")])
    return out


def load(root):
    hashes = {}
    p.require_trigger(rr.r.read(root / "pivot-timing.json", hashes))
    weight = None
    data = {}
    for job in range(3):
        obj = rr.r.read(root / "pivot-273" / f"headscan-{job}.json", hashes)
        check(
            all(obj[k] == v for k, v in p.metadata(job).items()) and obj["hooks"] == 8,
            "headscan identity",
        )
        weight = weight or obj["weight"]
        check(
            weight == obj["weight"] and set(weight) == set(map(str, p.LAYERS)),
            "projection norms",
        )
        energy = np.asarray(obj["energy"], float)
        check(
            energy.shape == (84, 11, 2)
            and np.isfinite(energy).all()
            and (energy >= 0).all(),
            "input energy",
        )
        for task, rec, mag in zip(p.tasks(job), obj["scores"], energy, strict=True):
            _, w, b = task
            check(task not in data, "duplicate")
            data[task] = decode(w, rec, b), mag
    check(
        len(data) == 252 and all(len(weight[str(i)]) == n for i, n in p.HEADS.items()),
        "coverage",
    )
    return data, weight, hashes


def effects(x, slot):
    return np.stack([x[f"add.{slot}"] - x["post19"], x["post27"] - x[f"cut.{slot}"]])


def features(data, weight):
    by_head = defaultdict(list)
    for (j, w, b), (x, mag) in data.items():
        for slot, key in enumerate(p.BLOCKS[b]):
            if key is None:
                check(not mag[slot].any(), "padded energy")
                continue
            by_head[key].append((j, w, effects(x, slot), mag[slot]))
    check(set(by_head) == set(p.ALL), "missing heads")
    rows = {}
    for (i, h), samples in by_head.items():
        changes = np.array([r[2] for r in sorted(samples)])
        check(changes.shape == (12, 2, 3, 2), "head trials")
        summary = changes.reshape(2, 6, 2, 3, 2).mean(1)
        # Sum the dyadic logits before dividing to keep exact ties tied.
        priority = changes[:, :, 2, p.T].reshape(2, 12).sum(axis=1) / 12
        rows[i, h] = {
            "layer": i,
            "head": h,
            "by_prompt": summary.tolist(),
            "score": float(priority.min()),
            "match": [
                *np.sqrt(np.mean([r[3] for r in samples], axis=0)).tolist(),
                weight[str(i)][h],
            ],
        }
    return rows


def select(rows):
    rng = random.Random(280679)
    result = {}
    for i, n in p.HEADS.items():
        keys = sorted(range(n), key=lambda h: (-rows[i, h]["score"], h))
        chosen = keys[:2]
        pool = sorted(keys[2:])
        matched = []
        for h in chosen:

            def distance(other, h=h, i=i):
                a, b = (np.array(rows[i, u]["match"]) for u in (h, other))
                check(
                    np.isfinite([a, b]).all() and min(a.min(), b.min()) >= 0,
                    "control norm",
                )
                diff = np.log(np.maximum(a, 1e-12) / np.maximum(b, 1e-12))
                return float(diff @ diff)

            k = min(pool, key=lambda other: (distance(other), other))
            matched.append(k)
            pool.remove(k)
        rng.shuffle(pool)
        result[str(i)] = {"selected": chosen, "matched": matched, "random": pool[:2]}
    return result


def spread(data):
    result = {}
    for tag in ("clean", "post19", "post27", "full.add", "full.cut"):
        x = np.array(
            [
                [[data[j, w, b][0][tag] for b in range(len(p.BLOCKS))] for w in p.WORDS]
                for j in range(2)
            ]
        )
        variation = np.ptp(x, axis=2)
        result[tag] = {
            "winner_changes": variation[:, :, 0, :].sum(1).astype(int).tolist(),
            "max_swing_range": variation[:, :, 2, :].max(1).tolist(),
            "wins_per_block": x[:, :, :, 0, :].sum(1).astype(int).tolist(),
        }
    return result


def main(root=p.ROOT):
    data, weight, hashes = load(root)
    rows = features(data, weight)
    ranking = sorted(rows, key=lambda pair: (-rows[pair]["score"], pair))
    return {
        "plan": lab_plan.digest(p.PLAN),
        "hashes": hashes,
        "axes": "by_prompt contains means for A/B by add/cut by wins, target gap, swing by left-to-right/right-to-left. Match contains RMS for add and cut and column norm. Six lists shared between prompts. Descriptive only.",
        "selection": select(rows),
        "reference_variation": spread(data),
        "heads": [rows[k] for k in ranking],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
