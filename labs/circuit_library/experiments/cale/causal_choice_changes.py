"""Descriptive four-choice transitions, with ties kept out of directional flips."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import causal_cascade as cascade
from experiments.cale import causal_cascade_report as final
from experiments.cale import causal_factor as factor
from experiments.cale import causal_factor_report as first
from experiments.cale import causal_gate_report as gate
from experiments.cale import causal_letter as letter
from experiments.cale import causal_letter_report as second
from experiments.cale import causal_relay as relay
from experiments.cale import causal_relay_report as third
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

ORDER = ("correct", "opposite", "other", "tie")


def categories(x, gold):
    """The opposite class is the letter of the other rank in the receiver's layout."""
    n = len(gold)
    check(n % 2 == 0 and x.shape == (n, 4) and np.isfinite(x).all(), "invalid choices")
    opposite = gold[np.arange(n) ^ 1]
    check(((gold >= 0) & (gold < 4) & (gold != opposite)).all(), "unpaired gold")
    pred = x.argmax(1)
    tied = (x == x.max(1, keepdims=True)).sum(1) > 1
    return np.select([tied, pred == gold, pred == opposite], [3, 0, 1], default=2)


def matrix(before, after):
    check(before.shape == after.shape, "incorrect pairing")
    tab = np.bincount(4 * before + after, minlength=16).reshape(4, 4)
    check(tab.sum() == len(before), "lost observations")
    return tab.tolist()


def analyze(rows, scores):
    check(
        all(
            a["block"] == b["block"]
            and a["form"] == b["form"]
            and (a["k"], b["k"]) == (1, 2)
            and a["letters"] == b["letters"]
            and a["options"] == b["options"]
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ),
        "incorrect receiver layout",
    )
    gold = np.array([r["gold"] for r in rows])
    result = {}
    for name, values in scores.items():
        a = np.asarray([values[r["id"]] for r in rows])
        result[name] = categories(a, gold)
    return {k: matrix(result["base"], v) for k, v in result.items()}


def components(rows, scores, factors=None):
    """Anchor both candidates to the same two noncandidate letters per receiver."""
    gold = np.array([r["gold"] for r in rows])
    other = gold[np.arange(len(rows)) ^ 1]
    keep = np.arange(4)[None, :]
    anchor = (keep != gold[:, None]) & (keep != other[:, None])
    check(len(rows) == 384 and (anchor.sum(1) == 2).all(), "invalid response letters")
    terms = {"gain": {}, "suppression": {}}
    for name, values in scores.items():
        z = np.asarray([values[r["id"]] for r in rows], dtype=float)
        ref = z[anchor].reshape(384, 2).mean(1)
        opposite = z[np.arange(384), other]
        correct = z[np.arange(384), gold]
        terms["gain"][name] = (opposite - ref).reshape(48, 8)
        terms["suppression"][name] = (ref - correct).reshape(48, 8)
    for term in terms.values():
        for name, x in term.items():
            if name != "base":
                term[name] = x - term["base"]
        term["base"] = np.zeros((48, 8))
        if factors:
            term.update(first.marginal(term, factors))
    return terms


def decompose(rows, scores, factors=None):
    terms = components(rows, scores, factors)
    return {
        k: {name: first.stats(m[k])["ci"] for name, m in terms.items()}
        for k in terms["gain"]
        if k not in ("base", "noop")
    }


def study(root, study_module, stats):
    out = root / study_module.NAME
    data, scores = gate.read_trials(out, study_module, stats.FROZEN)
    saved = preflight.read(out / "report.json")
    check(
        saved["scores"] == lab_plan.digest(scores) and saved["rules"] == stats.FROZEN,
        "different score source",
    )
    result = {"scores": saved["scores"]}
    for lang in ("ko", "en"):
        rows = [r for r in data if r["lang"] == lang]
        result[lang] = {
            "all": analyze(rows, scores),
            "components": decompose(
                rows, scores, getattr(study_module, "FACTORS", None)
            ),
        }
        if study_module is letter:
            for name, swapped in (("standard", False), ("swapped", True)):
                chosen = [r for r in rows if (r["letters"] != "ABCD") == swapped]
                check(len(chosen) == 192, "unbalanced label trial")
                result[lang][name] = analyze(chosen, scores)
    return result


def report(root):
    result = {
        "analysis": "Descriptive. Rows before, columns after. Unique top answer required. Components use all rows, relative to the mean of the other two letters, with paired 95% intervals. No change to registered tests.",
        "order": list(ORDER),
    }
    for p, stats in (
        (factor, first),
        (letter, second),
        (relay, third),
        (cascade, final),
    ):
        result[p.NAME] = study(root, p, stats)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent)
    print(json.dumps(report(parser.parse_args().root), indent=2))
