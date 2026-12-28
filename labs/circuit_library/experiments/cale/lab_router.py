"""Question-only routing and prompt format, shared with the offline runner."""

from collections import Counter

DOMAINS = ("math", "capital", "sort", "logic", "code")
LETTERS = "ABCD"


def text(r):
    return (
        r["question"]
        + "\n"
        + "  ".join(f"{k}) {v}" for k, v in zip(LETTERS, r["options"], strict=True))
        + "\nAnswer with one letter only."
    )


def features(q):
    import re

    t = " " + re.sub(r"\d+", "#", q.lower()) + " "
    return Counter(t[i : i + 3] for i in range(len(t) - 2))


def classify(q, train):
    import math

    x = features(q)

    def norm(a):
        return math.sqrt(sum(v * v for v in a.values())) or 1

    scores = {}
    for g in DOMAINS:
        scores[g] = max(
            sum(v * y[k] for k, v in x.items()) / (norm(x) * norm(y)) for y in train[g]
        )
    a, b = sorted(scores, key=scores.get, reverse=True)[:2]
    return a if scores[a] - scores[b] >= 0.03 and scores[a] >= 0.2 else "packed"
