"""Paired clean erasures and cross-letter readout in the original model."""

import json
import re

import numpy as np

from experiments.cale import pivot_atlas_report as atlas
from experiments.cale import pivot_plane as p
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check

BANKS = p.BANKS
ARMS = [bank + "." + op for bank in BANKS for op in p.OPS] + [
    "clean",
    "full1",
    "full2",
    "full3",
    "restore",
]


def validate(row, original):
    atlas.prev.screen.validate(row["scores"])
    aux = row["full"]
    check(
        set(aux) == set(original)
        and all(
            len(v) == 20 and v[:4] == v[-4:] == original[k] for k, v in aux.items()
        ),
        "native readout",
    )
    for j in range(0, 20, 4):
        atlas.prev.screen.raw.row("BCDE", {k: v[j : j + 4] * 2 for k, v in aux.items()})
    z = np.asarray(row["decoder"])
    sizes = np.asarray(row["dose"])
    check(z.shape == (4, 4, 4) and np.isfinite(z).all(), "decoder")
    check(
        sizes.shape == (2, 4, 4, 2) and np.isfinite(sizes).all() and (sizes >= 0).all(),
        "displacement",
    )


def load(root):
    spec = p.spec()
    check(spec == preflight.read(root / "pivot-plane-inputs.json"), "inputs")
    source = preflight.read(root / "pivot-atlas.json")
    records = {}
    hashes = {}
    geometry = None
    for job in range(3):
        read = atlas.prev.screen.raw.read
        shard = read(root / f"pivot-378/plane-{job}.json", hashes)
        assignment = p.assigned(job)
        prior = read(root / f"pivot-376/atlas-{job}.json", hashes)
        check(
            shard["spec"] == spec
            and shard["job"] == job
            and shard["assigned"] == assignment
            and re.fullmatch("[0-9a-f]{64}", shard["tokens"])
            and shard["permutation_layers"] == 40
            and shard["checkpoint"] == prior["checkpoint"]
            and len(shard["native"]) == 14,
            "identity",
        )
        check(
            shard["code"] == source["code"] == prior["code"]
            and shard["native"][:6] == prior["natural"][:6],
            "calibration",
        )
        geometry = geometry or shard["geometry"]
        check(shard["geometry"] == geometry and len(geometry) == 2, "direction repeat")
        for basis in geometry:
            a = np.asarray(basis["principal"])
            check(
                all(
                    re.fullmatch("[a-f0-9]{64}", basis[k])
                    for k in ("basis", "templates")
                )
                and a.shape == (4, 3)
                and np.isfinite(a).all()
                and np.allclose(a[0], 1)
                and (a >= 0).all()
                and (a <= 1.000001).all()
                and (np.diff(a, axis=1) <= 0).all(),
                "principal cosines",
            )
        for b in shard["native"]:
            atlas.prev.screen.validate(b)
        for j, (key, row) in enumerate(
            zip(assignment[96:], shard["records"], strict=True), 96
        ):
            check(row["item"] == key and key not in records, "duplicate or misplaced")
            n = 4 * (j % 16)
            validate(
                row, {k: v[n : n + 4] for k, v in shard["native"][j // 16].items()}
            )
            records[key] = row
    check(
        len(records) == 384
        and all(hashes[k] == v for k, v in source["hashes"].items()),
        "source hashes",
    )
    return records, geometry, hashes


def by_group(words, group, rows):
    def field(k):
        return np.array([row["scores"][k] + row["full"][k] for row in rows]).reshape(
            96, len(ARMS), 4, -1
        )

    top = field("top")
    values = field("values")
    letters = field("letters")
    labels = np.array([[ord(w[-1]) - 65 for w in q] for q in words])
    check(
        all(sorted(v) == [ord(c) - 65 for c in group] for v in labels.tolist()),
        "letters",
    )
    candidates = np.take_along_axis(letters, labels[:, None, None, :], -1)
    scores = candidates - candidates[:, 16:17]
    self_score = np.diagonal(scores, axis1=-1, axis2=-2)
    original = np.diagonal(candidates, axis1=-1, axis2=-2)
    strict = values[..., 0] > values[..., 1]
    right = top[..., 0] == labels[:, None, :] + 32
    won = right & strict
    lead = original - np.where(right, values[..., 1], values[..., 0])
    check(np.array_equal(lead > 0, won), "strict answer")
    eligible = {}
    for c in group:
        mask = labels == ord(c) - 65
        wins = won[:, 16][mask].reshape(4, 24).sum(1)
        mean = lead[:, 16][mask].reshape(4, 24).mean(1)
        eligible[c] = {
            "wins": int(wins.sum()),
            "blocks": wins.tolist(),
            "lead": mean.tolist(),
            "pass": bool(wins.sum() >= 80 and wins.min() >= 17 and mean.min() > 0),
        }
    gate = all(t["pass"] for t in eligible.values())
    dec = np.array([row["decoder"] for row in rows])
    # Template and unrelated control indices refer to matching alphabetical ranks.
    target = (labels - labels.min(1, keepdims=True))[:, None, :, None]
    expected = np.take_along_axis(dec, target, -1)[..., 0]
    correct = (expected == dec.max(-1)) & ((dec == expected[..., None]).sum(-1) == 1)
    count = correct.sum(2)
    dose = np.asarray([row["dose"] for row in rows])
    desired, measured = dose[..., 0], dose[..., 1]
    err = abs(desired - measured) / np.where(desired > 0, desired, 1)
    check((measured[desired == 0] == 0).all(), "zero displacement")
    erase = -(4 * self_score - scores.sum(-1)) / 3
    drops = erase[:, 0:16:4].mean(2)
    match = {}
    moved = []
    outcomes = {}
    for n, arm in enumerate(ARMS):
        k = n % 4
        gained = won[:, n] & ~won[:, 16]
        lost = won[:, 16] & ~won[:, n]
        a = {
            "correct": int(won[:, n].sum()),
            "tie": int((~strict[:, n]).sum()),
            "lost": int(lost.sum()),
            "gained": int(gained.sum()),
            "lead": float(lead[:, n].mean()),
        }
        if k and n < 20:
            rel = np.diagonal(np.roll(scores[:, n], -k, axis=2), axis1=1, axis2=2)
            change = (3 * rel + self_score[:, n] - scores[:, n].sum(-1)) / 2
            moved.append(change.mean(1))
            a["donor"] = int(
                (
                    strict[:, n] & (top[:, n, :, 0] == np.roll(labels, -k, axis=1) + 32)
                ).sum()
            )
            a["shift"] = float(change.mean())
        outcomes[arm] = a
    swaps = np.stack(moved, 1).reshape(96, 5, 3).mean(2)
    terms = {"full.margin": (swaps[:, 4], 0)}
    for i, j in enumerate((0, 2)):
        key = BANKS[j]
        match[key] = {}
        for action, z in (("read", count), ("erase", drops), ("swap", swaps)):
            mask = err[:, i, :1] if action == "erase" else err[:, i, 1:]
            if action != "read":
                match[key][action] = {
                    "max_error": float(mask.max()),
                    "over": int((mask > 0.03).sum()),
                    "n": int(mask.size),
                }
            tag = key + "." + action
            suffix = ".wins" if action == "read" else ".margin"
            terms[tag + suffix] = (z[:, j] - (1 if action == "read" else 0), 0)
            terms[tag + ".control" + suffix] = (z[:, j] - z[:, j + 1], 0)
    check(len(terms) == 13 and 248 + 4 * len(terms) <= 512, "budget")
    tests = trio_stats.evaluate(terms, family=512)
    verdict = {"full": gate and tests["full.margin"]["pass"]}
    for name, m in match.items():
        for action in ("read", "erase", "swap"):
            tag = name + "." + action
            verdict[tag] = (
                gate
                and all(v["pass"] for k, v in tests.items() if k.startswith(tag + "."))
                and (action == "read" or not m[action]["over"])
            )
    return {
        "native": eligible,
        "qualified": gate,
        "outcomes": outcomes,
        "tests": tests,
        "verdict": verdict,
        "matching": match,
        "decoded": dict(zip(BANKS, count.sum(0).tolist(), strict=True)),
        "erase": dict(zip(BANKS, drops.mean(0).tolist(), strict=True)),
        "swap": dict(zip((*BANKS, "full"), swaps.mean(0).tolist(), strict=True)),
        "stems": [
            {
                "stem": q[0][:4],
                "order": "".join(w[-1] for w in q),
                "read": count[i].tolist(),
                "erase": drops[i].tolist(),
                "swap": swaps[i].tolist(),
            }
            for i, q in enumerate(words)
        ],
    }


def main(root=p.ROOT):
    rows, geometry, hashes = load(root)
    cohorts = {}
    for j, label in enumerate("AB"):
        cohorts[label] = {}
        for i, key in enumerate(p.FAMILIES):
            offset = 96 + 192 * j + 96 * i
            cohorts[label][key] = by_group(
                p.panels()[j + 1][i * 96 : i * 96 + 96],
                key,
                [rows[t] for t in range(offset, offset + 96)],
            )
    all_groups = [z for g in cohorts.values() for z in g.values()]
    return {
        "spec": p.spec(),
        "hashes": hashes,
        "geometry": geometry,
        "replicated": {
            k: all(z["verdict"][k] for z in all_groups)
            for k in all_groups[0]["verdict"]
        },
        "cohorts": cohorts,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
