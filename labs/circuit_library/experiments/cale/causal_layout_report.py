"""Score transferred answer values vs letters, preserving the list as the sampling unit."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_layout as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check, correct

FROZEN = "9f0f5100ef36d83a899a5b6c7d1297e045f01727da280876d1c12d8f94f0ff24"


def take(z, idx):
    return np.take_along_axis(z, idx[..., None], axis=-1)[..., 0]


def stats(z, labels, truth):
    # Each quartet has two index pairs, one in each layout.
    n = len(labels)
    check(
        np.array_equal(np.sort(labels, axis=1), np.tile(np.arange(4), (n, 1))),
        "answers overlap",
    )
    value = labels[:, [1, 0, 3, 2]]
    letter = labels[:, [3, 2, 1, 0]]
    other = labels[:, [2, 3, 0, 1]]

    def diff(name):
        return take(z[name], value) - take(z[name], letter)

    raw = diff("cross")
    delta = raw - diff("base")
    per_list = delta.mean(1)
    rng = np.random.default_rng(p.SEED)
    lo, hi = np.quantile(
        rng.choice(per_list, size=(p.RULES["draws"], n)).mean(1), [0.025, 0.975]
    )
    directions = delta.reshape(n, 2, 2).mean((0, 1))
    all_good = (z["base"].argmax(2) == truth).all(1)
    verdict = "undetermined"
    if lo > 0 and raw.mean() > 0 and min(directions) > 0:
        verdict = "value"
    if hi < 0 and raw.mean() < 0 and max(directions) < 0:
        verdict = "letter"
    counts = {}
    for k, x in z.items():
        pick = x.argmax(2)
        counts[k] = {
            "correct": int((pick == truth).sum()),
            "opposite_value": int((pick == value).sum()),
            "opposite_letter": int((pick == letter).sum()),
            "same_index_letter": int((pick == other).sum()),
            "opposite_margin_change": float(
                (take(x - z["base"], value) - take(x - z["base"], labels)).mean()
            ),
            "value_if_all_correct": int((pick[all_good] == value[all_good]).sum()),
            "letter_if_all_correct": int((pick[all_good] == letter[all_good]).sum()),
        }
    return {
        "lists": n,
        "all_four_correct": int(all_good.sum()),
        "value_minus_letter_post": float(raw.mean()),
        "delta_by_direction": directions.tolist(),
        "delta_ci": [float(lo), float(delta.mean()), float(hi)],
        "decision": verdict,
        "counts": counts,
    }


def report(out):
    rules = preflight.read(out / "rules.json")
    check(
        lab_plan.digest(rules) == FROZEN and rules == p.contract(), "protocol changed"
    )
    rows = p.items()
    active = [r for r in rows if r["group"] == "code"]
    labels = np.array([r["gold"] for r in active]).reshape(-1, 4)
    result = {}
    for g in p.GROUPS:
        batch = [r for r in rows if r["group"] == g]
        data = preflight.read(out / f"{g}.json")
        check(
            data["rows"] == lab_plan.digest(batch) and data["rules"] == FROZEN,
            "trial mismatch",
        )
        check(set(data["scores"]) == set(p.ARMS), "incomplete arms")
        check(
            all(
                a["options"] == b["options"] for a, b in zip(active, batch, strict=True)
            ),
            "different layouts",
        )
        scores = {}
        for name, v in data["scores"].items():
            correct(batch, v)
            scores[name] = np.array([v[r["id"]] for r in batch], float).reshape(
                p.N, 4, 4
            )
        truth = np.array([r["gold"] for r in batch]).reshape(p.N, 4)
        result[g] = stats(scores, labels, truth)
        result[g]["scores"] = lab_plan.digest(data["scores"])
        if g == "ignored":
            # Pseudo-indices are useful only as a null contrast for the unchanged answer.
            result[g]["decision"] = "control"
    result["agreed"] = (
        result["code"]["decision"]
        if result["code"]["decision"] == result["position"]["decision"]
        else "undetermined"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", nargs="?", type=Path, default=Path(__file__).with_name(p.NAME)
    )
    print(json.dumps(report(parser.parse_args().out), indent=2))
