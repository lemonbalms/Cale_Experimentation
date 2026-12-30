"""Order, rivals and strict margins on transposed endpoints with the same prefix."""

import numpy as np

from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_juniper_data as data
from experiments.cale import pivot_juniper_effects as e
from experiments.cale.causal_stats import check

EDITS = ("original", "half", *p.EDITS)
BINS = [0, 0.5, 1, 2]
d = data.d


def outcome(scores, truth, penultimate):
    # The first 26 values include the intended item even outside the top two.
    target = scores[np.arange(len(scores)), truth - 32]
    rival = np.where(scores[:, -4] == truth, scores[:, -1], scores[:, -2])
    lead = target - rival
    check(np.array_equal(lead > 0, d.win(scores) == truth), "full vocabulary win")
    prior = scores[np.arange(len(scores)), penultimate - 32]
    return {
        "margin": lead,
        "correct": lead > 0,
        "rival": (prior == rival) & (penultimate != truth),
        "tied": lead == 0,
        "winner": d.win(scores),
    }


def endpoint(jobs, i, k):
    start = i // 8 * 96
    words = [
        next(w for w in pair if w[-1] != "A") for pair in p.pairs()[start : start + 96]
    ]
    last = i % 2
    truth = np.array([ord(w[-1 if last else 0]) - 33 for w in words])
    penultimate = np.array([ord(w[-2]) - 33 for w in words])
    x = np.array([ord(w[-2 if i < 16 else -1]) - 33 for w in words])
    base = data.read(jobs, i, lambda row: row["alphabet"][k])[:, 1]
    left = base[np.arange(96), x - 32]
    trials = {}
    for edit in EDITS:
        v = data.read(jobs, i, lambda row, edit=edit: data.bank(row, k)[edit])[:, 1]
        y = base.copy()
        y[:, 2] = v[:, 2]
        y[:, -4:] = v[:, -4:]
        check(
            np.array_equal(v[:, 4], y[np.arange(96), [ord(w[0]) - 65 for w in words]]),
            "first letter score",
        )
        if edit == "original":
            check(np.array_equal(y, base), "unedited endpoint")
        trials[edit] = {**outcome(y, truth, penultimate), "gap": y[:, 2] - left}
    return words, trials


def summary(words, trials):
    base = trials["original"]
    idx = np.searchsorted(BINS, base["margin"], side="left")
    out = {}
    for key, t in trials.items():
        won = t["correct"]
        lost = base["correct"] & ~won
        saved = ~base["correct"] & won

        def counts(mask, won=won, lost=lost, saved=saved, t=t):
            return {
                k: int((v & mask).sum())
                for k, v in {
                    "n": np.ones_like(won),
                    "wins": won,
                    "losses": lost,
                    "rescues": saved,
                    "lost_to_tie": lost & t["tied"],
                    "lost_with_penultimate": lost & t["rival"],
                }.items()
            }

        out[key] = {
            **counts(idx >= 0),
            "gap": float(t["gap"].mean()),
            "margin": float(t["margin"].mean()),
            "by_margin": [counts(idx == j) for j in range(5)],
            "events": [
                {
                    "index": int(j),
                    "word": words[j],
                    "before": float(base["margin"][j]),
                    "after": float(t["margin"][j]),
                    "winner": int(t["winner"][j]),
                    "penultimate_rival": bool(t["rival"][j]),
                }
                for j in np.flatnonzero(lost | saved)
            ],
        }
    return out


def analyze(jobs):
    results, tests, cohorts = {}, {}, {}
    for i in range(8, 16, 2):
        for k in (p.NATIVE, "pulse"):
            paired = {}
            for j in (i, i + 1):
                key = ".".join((*p.FRAMES[j % 8], k))
                forward, a = endpoint(jobs, j, k)
                reverse, b = endpoint(jobs, j + 8, k)
                check(
                    all(
                        v == w[:4] + w[-1] + w[-2]
                        for w, v in zip(forward, reverse, strict=True)
                    ),
                    "counterbalanced order",
                )
                results[key] = {"XC": summary(forward, a), "CX": summary(reverse, b)}
                paired[p.FRAMES[j % 8][-1]] = (a, b)
            contrasts = {}
            for cue, (a, b) in paired.items():
                for edit in EDITS:
                    contrasts[cue + "." + edit + ".order"] = (
                        a[edit]["gap"] - b[edit]["gap"]
                    )
                for suffix, q in (("XC", a), ("CX", b)):
                    contrasts[cue + "." + suffix + ".dose"] = (
                        q["half"]["gap"] - q["protected"]["gap"]
                    )
                    contrasts[cue + "." + suffix + ".wins"] = (
                        q["half"]["correct"].astype(int) - q["protected"]["correct"]
                    )
                    for edit in EDITS[1:]:
                        lost = q["original"]["correct"] & ~q[edit]["correct"]
                        contrasts[cue + "." + suffix + "." + edit + ".rival"] = (
                            lost * np.where(q[edit]["rival"], 1, -1)
                        )
            for edit in EDITS:
                contrasts[edit + ".last_first"] = (
                    contrasts["last." + edit + ".order"]
                    - contrasts["first." + edit + ".order"]
                )
            cohorts.setdefault(k, []).append(contrasts)
            tests[".".join((*p.FRAMES[i % 8][:2], k))] = {
                name: {d: e.sign(f * v) for d, f in e.DIRECTIONS.items()}
                for name, v in contrasts.items()
            }
    intervals = {k: e.intervals(v) for k, v in cohorts.items()}
    passed = {
        k: {
            name: {
                d: all(
                    t[name][d]["pass"]
                    for key, t in tests.items()
                    if key.endswith("." + k)
                )
                for d in e.DIRECTIONS
            }
            for name in bank
        }
        for k, bank in intervals.items()
    }
    return {
        "frames": results,
        "tests": tests,
        "intervals": intervals,
        "passed": passed,
        "bins": BINS,
    }
