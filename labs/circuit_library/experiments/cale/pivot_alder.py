"""Disjoint pathway and transition confirmation with the frozen Oak decoder rows."""

import hashlib
import itertools
import json
import random
from functools import lru_cache
from math import comb
from types import SimpleNamespace

from experiments.cale import lab_plan
from experiments.cale import pivot_oak as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
fit, NATIVE, FULL, TARGET = old.fit, old.NATIVE, old.FULL, old.TARGET
SEED = 289571
FAMILY = 16384
REFERENCE = "c733af468c0989c0df3778a78a7d2b1157c9c829e454980aca44c42dc43b400f"
CAL = "46929c8acaff2583789d038fb93e692eaa85328499dfb3f47abd1ecd7f032c26"
KEYS = ("alder", "alder1", "alder2", "alder3")
SWAPS = ("core", "pulse")
SOURCES = tuple(k + side for k in SWAPS for side in ("", ".plus", ".minus"))
ARMS = (NATIVE, FULL, *SOURCES)
PANELS = old.PANELS
EDITS = ("protected", "plus", "minus")
BITS = {"carry": 1, "shared": 2, "experts": 4, "attention": 8, "mlp": 16}
PRIMARY = ("drop", "pair", "other", "direct", "live")
TESTS = ("rescue", "loss", "loss.plus", "loss.minus", "raw.flip")
N = 960


def miss(n, rate):
    """Exact failure probability for zero reversals including empty blocks."""
    check(n % 4 == 0 and n > 0 and 0 <= rate <= 1, "power inputs")
    no = (1 - rate) ** (n // 4)

    def below(m):
        return sum(
            comb(m, t) * rate**t * (1 - rate) ** (m - t) for t in range(min(20, m + 1))
        )

    return max(
        0.0,
        min(
            1.0,
            1
            - (1 - no) ** 4
            + sum(
                (-1) ** i * comb(4, i) * no**i * below((4 - i) * n // 4)
                for i in range(5)
            ),
        ),
    )


@lru_cache(maxsize=1)
def power():
    raw = (ROOT / "pivot-oak.json").read_bytes()
    check(
        hashlib.sha256(raw).hexdigest() == REFERENCE
        and 2**-20 < 0.025 / FAMILY < 2**-19,
        "prior signature",
    )
    data = json.loads(raw)
    result = {}
    for k in SWAPS:
        rows = [
            r["contrasts"][k][1]["tests"]
            for name, r in data["frames"].items()
            if name.startswith("AC.")
        ]
        rates = [[r[q + ".more"]["for"] for r in rows] for q in TESTS]
        check(
            len(rows) == 4
            and not any(r[q + ".more"]["against"] for q in TESTS for r in rows),
            "pilot reversals",
        )
        values = {
            str(n): round(
                max(0.0, 1 - sum(miss(n, a / 96) for row in rates for a in row)), 8
            )
            for n in range(96, 2977, 96)
        }
        result[k] = {
            "favorable": rates,
            "joint_lower": values,
            "first_95": next(int(n) for n, v in values.items() if v >= 0.95),
        }
    check(result["core"]["first_95"] == N, "planned size")
    return result


PLAN = {
    "version": 457,
    "seed": SEED,
    "family": FAMILY,
    "calibration": CAL,
    "source": REFERENCE,
    "frames": FRAMES,
    "panels": PANELS,
    "N": N,
    "target": TARGET,
    "bits": BITS,
    "readout": EDITS,
    "sources": SOURCES,
    "tests": TESTS,
    "power": "Plan before observing outcomes. Union bound on all 20 primary paired AC last-C passage tests using 453 empirical per-wording rates and no reversals. Four equal blocks and p<.025/16384. Choose first multiple of 96 with >=.95 lower bound. Not a guaranteed power under shifts or reversals. Secondary pulse has rarer events; report low support. No sequential decisions.",
    "sample": "960 new ordinary AC stems. Block 0 contains 96 with aligned BD and B/D-initial AC panels for full pathway mapping. Blocks 1-3 each add 288 AC with the same four wordings and first/last cues. All share the fixed previous 453 edit and do not refit. Same-item ties excluded. Require 453 eligibility criteria on every 96-stem chunk (report failures), pooled displacement and cosine controls within .05, .95 original strict-win retention and <=.5 mean absolute C drift on clean first and last under protected and both readout controls; report paired score contrast separately from raw live impact. Primary conditional attenuation requires <=.5 origin MAE on last C. No accuracy filter for scores.",
    "457": "Perturb 38 by AC pairing and fixed +36 as in 453 with matched upstream turns. At native vs perturbed with 404 held at native, take the exact 5-way crossing of 38 residual, 38 shared gated write (intrinsic gate included), 38 routed experts with output gain applied to both branches, 39 attention write and 39 MLP write. Shapley-average suppression on the C decoder edit corrected for baseline over 120 orders. Track singleton and leave-one-out losses, sum and endpoint closure. Compare each factor vs zero, absolute input and decoder nulls and every competing factor in both directions. Prespecified focus first cue with C ending at +36 and replicate BD-start. Contrast paired perturbation, last cue and other endings. Eligibility and geometry separate from outcome.",
    "458": "Independently recalculate 39 after every one of eight 38 treatments with channel held. Test necessary and sufficient bundles by reopening residual only, MLP only, replacing shared alone or routed and gain alone. Test the same 38 contrasts with 39 writes frozen to unperturbed values. Compare restoring channel 404 from clamped to live, and moving only its product into native shared input. Verify native, full and clamped replay, sign and magnitude of C changes, vocabulary and restore with serialized component. A response persisting during 404 clamping does not by itself identify an exclusive route.",
    "459": "Extend all primary 453 AC effects on all 960 ordinary independent stems. Sign test each phrase separately for 0+3 vs 1+2 recovery, loss of live recoveries to the protected edit vs zero and each matched row edit, net correct-to-incorrect live change among original correct. Require all phrase tests for the named comparison. Compare live attenuation and 0+3 contribution against first and nulls. Report absolute rates, non-C side effects and alternate direction. Scope controls BD, B/D starts on 96 only.",
    "460": "One-sided paired sign tests over 96 or 960 independent stems as applicable, ties excluded, p<.025/16384 plus positive net in each of four fixed equal consecutive blocks. Same correction across all tests. Report each wording, never treat repetitions as independent. Hash archived calibration and raw evidence; audit permutations, unchanged outside C, token digests, restored weights and logits. No pooling controls with extended cohort.",
}


def history():
    seen, full, middle = old.history()
    for pair in old.pairs():
        for w in pair:
            seen.update((frozenset(w[:-1]), frozenset(w[1:])))
            full.add(frozenset(w))
            middle.add(frozenset(w[1:5]))
    check(len(middle) == 1152, "prior middles")
    return seen, full, middle


@lru_cache(maxsize=1)
def pairs():
    seen, full, middle = history()
    rng = random.Random(SEED)
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = list(itertools.combinations(alphabet, 4))
    rng.shuffle(pool)
    groups = [[] for _ in PANELS]
    # Select candidates using only the five- and six-letter sets to be evaluated.
    # Match distinct prefix sets globally so an early arbitrary first letter
    # cannot consume the only unused prefix of a later stem.
    rows = []
    for mid in pool:
        if frozenset(mid) in middle:
            continue
        m = "".join(rng.sample(mid, 4))
        possible = []
        for y in rng.sample(alphabet, len(alphabet)):
            if y in m or any(frozenset(m + c) in seen for c in y + "AC"):
                continue
            if any(frozenset(y + m + c) in full for c in "AC"):
                continue
            possible.append(y)
        if possible:
            rows.append((m, possible))
    used = {}
    prefixes = {}
    options = {}
    panels = {}

    def assign(m, visited):
        for y in options[m]:
            key = frozenset(m + y)
            if key in visited:
                continue
            visited.add(key)
            if key not in used or assign(used[key], visited):
                used[key] = m
                prefixes[m] = y
                return True
        return False

    for m, choices in rows:
        if len(panels) == 96:
            break
        prime = "BD"[len(panels) % 2]
        if any(frozenset(m + c) in seen for c in "BD") or any(
            frozenset(prime + m + c) in full for c in "AC"
        ):
            continue
        options[m] = [
            y for y in choices if all(frozenset(y + m + c) not in full for c in "BD")
        ]
        if assign(m, set()):
            panels[m] = prime
    check(len(panels) == 96, "aligned controls")
    for m, choices in rows:
        if m in panels:
            continue
        options[m] = choices
        assign(m, set())
        if len(prefixes) == N:
            break
    check(len(prefixes) == N, f"unused AC stems {len(prefixes)} of {len(rows)}")
    for m, y in prefixes.items():
        order = rng.sample(range(2), 2)
        for i in (0, 1, 2) if m in panels else (1,):
            stem = (panels[m] if i == 2 else y) + m
            groups[i].append([stem + PANELS[i][k] for k in order])
    check(list(map(len, groups)) == [96, N, 96], "sample")
    return groups


def layout(block):
    groups = pairs()
    if block == 0:
        return [pair for g in groups for pair in g[:96]]
    check(1 <= block <= 3, "block")
    i = 96 + (block - 1) * 288
    return groups[1][i : i + 288]


@lru_cache(maxsize=4)
def spec(block=0):
    return {
        "reference": REFERENCE,
        "previous": lab_plan.digest(old.spec()),
        "index": old.spec()["index"],
        "plan": lab_plan.digest(PLAN),
        "all": lab_plan.digest(pairs()),
        "block": block,
        "pairs": lab_plan.digest(layout(block)),
        "power": power(),
    }


def study(block):
    return SimpleNamespace(
        ROOT=ROOT, PRIOR=PRIOR, spec=lambda: spec(block), pairs=lambda: layout(block)
    )


if __name__ == "__main__":
    for b, key in enumerate(KEYS):
        data = json.dumps(spec(b), indent=2, allow_nan=False) + "\n"
        path = ROOT / f"pivot-{key}-inputs.json"
        if path.exists():
            check(path.read_text() == data, "frozen specification")
        else:
            with path.open("x") as stream:
                stream.write(data)
        print(b, spec(b)["pairs"])
    print({k: d["first_95"] for k, d in power().items()})
