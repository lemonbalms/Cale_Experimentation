"""Prospective counts only. No score reads and no changes to the 473 analysis."""

import itertools
import random
from math import comb

from experiments.cale import pivot_fir as p
from experiments.cale.causal_stats import check


def candidates(seed=295101):
    five, six, mid = map(set, p.history())

    def add(pair):
        a, b = pair
        check(a[:-1] == b[:-1] and {a[-1], b[-1]} == set("AC"), "paired endings")
        f = {frozenset(q) for w in pair for q in (w[:-1], w[1:])}
        s = {frozenset(w) for w in pair}
        m = frozenset(a[1:5])
        if not f.isdisjoint(five) or not s.isdisjoint(six) or m in mid:
            return False
        five.update(f)
        six.update(s)
        mid.add(m)
        return True

    for pair in p.pairs()[:192]:
        check(add(pair), "history conflict")
    rng = random.Random(seed)
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = [(m, *k) for m in "BD" for k in itertools.combinations(alphabet, 3)]
    rng.shuffle(pool)
    for seq in pool:
        if frozenset(seq) in mid:
            continue
        v = rng.sample(seq, 4)
        if v[-1] in "BD":
            v[0], v[-1] = v[-1], v[0]
        for x in rng.sample(alphabet, len(alphabet)):
            if x in v:
                continue
            pair = tuple(x + "".join(v) + c for c in "AC")
            if add(pair):
                yield pair
                break


def minimum(family):
    check(type(family) is int and family >= 1, "family")
    # 2^-k < .025 / family  iff 2^k > 40*family.
    return (40 * family).bit_length()


def opportunity(n, rate, family=p.FAMILY):
    """IID upper bound for one wording, no new losses and every error repaired."""
    check(n in range(4, 961, 4) and 0 <= rate <= 1, "size or probability")
    k = minimum(family)

    def exclude(blocks):
        left = n - blocks * (n // 4)
        return sum(
            comb(left, i) * rate**i * (1 - rate) ** (n - i) for i in range(k, left + 1)
        )

    return sum((-1) ** j * comb(4, j) * exclude(j) for j in range(5))


if __name__ == "__main__":
    stems = list(candidates())
    print("available in this draw", len(stems))
    for n in (96, 288, 384, 480):
        print(n, *(f"{opportunity(n, v):.6f}" for v in (0.04, 0.06, 0.08)))
