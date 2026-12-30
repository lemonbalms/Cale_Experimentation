"""Validate provenance, movement geometry, complete scores and paired temporal traces."""

import hashlib
import itertools
import json

import numpy as np

from experiments.cale import pivot_pine_data as pine
from experiments.cale import pivot_sorrel_data as prev
from experiments.cale import pivot_thyme as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_phrase_report import eligibility

TOKENS = [
    "367f081ac4d5629b60ec4924c4d9f7850bbd2fbee0f0c997e4a26de54bc2c68e",
    "e9ea52455d3872c269968ad3a83c303ddafa6408ad3878c2132c29c9360e1f90",
    "403d9c3ac42a3135ac7c374c4ac14db4f0924b63207950aaf5effc4bacf60dda",
]
FRONT = ("m0", "m1")
EDGES = tuple(str(a) + str(b) for a, b in itertools.combinations(range(4), 2))
BRANCHES = (*p.PATHS, *p.CONTRASTS)
CONTROL = tuple(mode + "." + site for mode, sites in p.PATHS.items() for site in sites)
KEYS = tuple(mode + "." + v for mode in p.PATHS for v in p.VARIANTS)
NUM = len(p.METRICS)


def inventory(h):
    names = {*p.ENDPOINTS, *(k + "." + v for k in FRONT for v in p.VARIANTS[1:])}
    if h in p.TRACED:
        names.update("donor." + r for r in p.ROUTES if r != "live")
        names.update(f"{k}.{r}" for k in KEYS for r in p.ROUTES)
    return names


def validate(s, first, pair):
    y = pine.numbers(list(s.values()), (len(s), 64, 15))
    pine.check_scores(y[:, :, :9], first)
    frozen, rival, current, best, mark, space = np.moveaxis(y[:, :, 9:], 2, 0)
    pt = np.asarray(s["PT"])
    exclude = [ord(k) - 33 for k in pair]
    check(
        np.all(frozen == pt[:, 11])
        and np.all(rival <= best)
        and np.all((current != frozen) | (best == rival))
        and np.all(best <= y[:, :, 7])
        and not np.isin(current, exclude).any()
        and np.all(current >= 0)
        and (current.astype(int) == current).all(),
        "outside competitor",
    )
    for col in (5, 6):
        tok, score = y[:, :, col], y[:, :, col + 2]
        check(
            np.all(np.isin(tok, exclude) | (best >= score))
            and np.all((current != tok) | (best == score))
            and np.all((frozen != tok) | (rival == score)),
            "outside rank",
        )
    for tok, value in [
        (332, mark),
        (357, space),
        (first, y[:, :, 4]),
        *((i + 32, y[:, :, i]) for i in range(4) if i + 32 not in exclude),
    ]:
        check(
            np.all(value <= best)
            and np.all((tok != frozen) | (value == rival))
            and np.all((tok != current) | (value == best)),
            "outside identity",
        )


def load(root, *, plan=p, key="thyme", number=545, tokens=TOKENS):
    hashes = {}

    def read(name):
        buf = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(buf).hexdigest()
        return json.loads(buf)

    ref = read("pivot-lattice.json")
    check(
        hashes["pivot-lattice.json"] == plan.PRIOR
        and read(f"pivot-{key}-inputs.json") == plan.spec(),
        "fixed plan",
    )
    jobs = []
    for j in range(3):
        src = f"pivot-406/lattice-{j}.json"
        old = read(src)
        data = read(f"pivot-{number}/{key}-{j}.json")
        check(
            hashes[src] == ref["hashes"][src]
            and data["job"] == j
            and data["spec"] == plan.spec()
            and data["prior"] == plan.PRIOR
            and data["tokens"] == tokens[j]
            and data["source"] == old["source"]
            and data["weights"] == old["weights"]
            and data["undo_layers"] == 9
            and data["permutation_layers"] == 40
            and len(data["rows"]) == 32
            and len(data["events"]) == 8
            and len(data["fold"]) == 39
            and all(
                c == 64 and 0 <= f <= 64 and 190 - 64 * f <= v <= 190
                for c, v, f in data["fold"]
            ),
            "source and decoder",
        )
        for block in data["events"]:
            check(set(block) == set(EDGES), "six crossed wordings")
            for e in block.values():
                check(set(e) == set(p.SIGNALS), "signal split")
                for values in e.values():
                    v = pine.numbers(values, (32, 79))
                    check(
                        (v[:, 0] >= 0).all()
                        and np.allclose(
                            v[:, 1:].sum(1), v[:, 0], rtol=1e-10, atol=1e-8
                        ),
                        "path decomposition",
                    )
        for i, row in enumerate(data["rows"]):
            offset = i // 8 * 96
            words = [
                w for pair in plan.pairs()[offset + j : offset + 96 : 3] for w in pair
            ]
            first = np.asarray([ord(x[0]) - 33 for x in words])
            h = i % 8 // 2
            live = h in p.TRACED
            check(
                set(row) == {"scores", "controls", "align"}
                and set(row["scores"]) == inventory(h)
                and set(row["controls"])
                == (set(FRONT + CONTROL) if live else set(FRONT))
                and set(row["align"]) == (set(KEYS) if live else set()),
                "full inventory",
            )
            validate(row["scores"], first, p.PANELS[i // 8][:2])
            for gram in row["controls"].values():
                prev.prior.turns.validate_gram(gram, (2, 4))
            for v in row["align"].values():
                z = pine.numbers(v, (32, 2, 3))
                target = np.array(
                    [
                        data["events"][2 * (i // 8) + i % 2]["03"][name]
                        for name in p.SIGNALS
                    ]
                )[:, :, 0].T
                check(
                    (z[:, :, 1:] >= 0).all()
                    and np.allclose(z[:, :, 1], target, rtol=1e-9, atol=1e-8)
                    and (
                        abs(z[:, :, 0])
                        <= np.sqrt(z[:, :, 1] * z[:, :, 2]) * (1 + 1e-10) + 1e-8
                    ).all(),
                    "paired alignment",
                )
        jobs.append(data)
    return jobs, {
        "hashes": hashes,
        "spec": plan.spec(),
        "tokens": tokens,
        "fold": [job["fold"] for job in jobs],
    }


def combine(arrays):
    return np.stack(arrays, 1).reshape(96, *np.shape(arrays[0])[1:])


def measure(y, truth, end):
    truth_score = y[np.arange(96), np.minimum(4, truth - 32)]
    correct = y[:, 5] == truth
    strict = y[:, 7] > y[:, 8]
    margin = truth_score - np.where(correct, y[:, 8], y[:, 7])
    letter = end - 32
    peer = letter ^ 2
    target = y[:, letter]
    partner = y[:, peer]
    check(np.array_equal(margin > 0, strict & correct), "strict output")
    # Target always refers to the original ENDING even on the first-letter control.
    return np.column_stack(
        (
            strict & correct,
            margin,
            (y[:, 5] == peer + 32) & strict,
            target - partner,
            target,
            partner,
            y[:, 10],
            partner - y[:, 12],
            correct,
            ~strict,
            y[:, 5],
            y[:, 11],
            y[:, 12],
            y[:, 13],
            y[:, 14],
        )
    )


def frame(jobs, i, *, plan=p):
    rows = [j["rows"] for j in jobs]
    offset = i // 8 * 96
    truth = np.array(
        [
            [ord(w[-1 if i % 2 else 0]) - 33 for w in sorted(pair)]
            for pair in plan.pairs()[offset : offset + 96]
        ]
    )
    pair = p.PANELS[i // 8][:2]
    h = i % 8 // 2
    sides = [{}, {}]
    for k in sorted(inventory(h)):
        raw = prev.prior.read(rows, i, "scores", k, plan=plan)
        for j, c in enumerate(pair):
            sides[j][k] = measure(raw[:, j], truth[:, j], ord(c) - 33)
    baseline = eligibility({"lead": np.stack([s["host"][:, 1] for s in sides], 1)})
    controls = {
        k: prev.dose([job[i]["controls"][k] for job in rows])
        for k in rows[0][i]["controls"]
    }
    alignment = {
        k: combine([job[i]["align"][k] for job in rows]) for k in rows[0][i]["align"]
    }
    return baseline, controls, sides, alignment
