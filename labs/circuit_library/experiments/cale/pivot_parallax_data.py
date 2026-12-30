"""Recover paired letter/cue outcomes and invariant non-B/D competitors."""

import numpy as np

from experiments.cale import pivot_parallax as p
from experiments.cale import pivot_ribbon_report as intake
from experiments.cale.causal_stats import check

s = intake.s
HELD = (p.NATIVE, *(k + ".7" for k in p.SOURCES))
LABELS = np.array([33, 35])
METHODS = ("raw", "anchor", "bias")


def validate(row, i):
    check(
        set(row)
        == {"scores", "held", "reader", "turns", "coefficient", "geometry", "restored"}
        and row["restored"] == p.prior.HEAD,
        "record",
    )
    validate_scores(row, p, HELD, HELD[:2])


def validate_scores(row, plan, held, baselines):
    s.coverage(row, plan)
    s.r.base.r.numbers(row["coefficient"], (64,))
    check(
        tuple(row["held"]) == held and row["held"][p.NATIVE] == row["scores"][p.NATIVE],
        "native",
    )
    for v in row["held"].values():
        s.r.base.r.screen.validate(v)
    check(tuple(row["reader"]) == plan.STATES, "both contexts")
    for state, arm in zip(plan.STATES, baselines, strict=True):
        rec = row["reader"][state]
        check(
            tuple(rec) == ("other", *plan.READERS)
            and rec["restore"] == rec["original"],
            "reader restoration",
        )
        for mode in plan.READERS:
            s.r.base.r.numbers(rec[mode], (64, 2))
        q = row["held" if arm in held else "scores"][arm]
        letters = np.array(q["letters"])
        check(np.array_equal(rec["original"], letters[:, [1, 3]]), "B/D alignment")
        tokens, score = rec["other"]
        check(
            len(tokens) == 64
            and all(type(t) is int and 0 <= t and t not in LABELS for t in tokens),
            "competitor ids",
        )
        values = s.r.base.r.numbers(score, (64,))
        check(
            (values >= np.delete(letters, [1, 3], axis=1).max(1)).all(),
            "alphabet competitor",
        )
        for k, (ids, top) in enumerate(zip(q["top"], q["values"], strict=True)):
            rival = next(
                (v for t, v in zip(ids, top, strict=True) if t not in LABELS), None
            )
            if rival is None:
                check(values[k] <= top[-1], "other below top two")
            else:
                check(values[k] == rival, "top competitor")
            if 32 <= tokens[k] < 58:
                check(letters[k, tokens[k] - 32] == values[k], "other letter")


def align(jobs, i, plan=p, held=HELD, *, displacements=False):
    """Column 0 is B and column 1 D at the varied position, including unasked controls."""
    panel = i // 8
    first = i % 2 == 0
    words = plan.pairs()[panel * 96 : (panel + 1) * 96]
    requested = panel == 2 or first == (panel == 1)
    pos = 0 if first else -1
    varied = pos if requested else -1 if first else 0
    flip = [pair[0][varied] == "D" for pair in words]

    def orient(x):
        x = x.copy()
        x[flip] = x[flip, ::-1]
        return x

    def fetch(*path):
        all_jobs = []
        for batch in jobs:
            obj = batch[i]
            for part in path:
                obj = obj[part]
            z = np.asarray(obj)
            all_jobs.append(z.reshape(32, 2, *z.shape[1:]))
        return orient(s.r.base.order(all_jobs))

    answer = orient(np.array([[ord(w[pos]) - 33 for w in pair] for pair in words]))
    check(
        np.all(answer == LABELS)
        if requested
        else np.all((answer != LABELS) & (answer[:, ::-1] == answer)),
        "requested endpoint",
    )
    stats = {}
    for group, arms in (("scores", plan.ARMS), ("held", held[1:])):
        for arm in arms:
            top = fetch(group, arm, "top")
            v = fetch(group, arm, "values")
            letters = fetch(group, arm, "letters")
            goal = np.take_along_axis(letters, (answer - 32)[..., None], 2)[..., 0]
            lead = goal - np.where(top[..., 0] == answer, v[..., 1], v[..., 0])
            strict = v[..., 0] > v[..., 1]
            c = lead > 0
            if arm == p.NATIVE:
                original = c
            gap = (letters[:, :, 1] - letters[:, :, 3]) * [1, -1]
            stats[arm] = {
                "C": c,
                "T": original & strict & (top[..., 0] == LABELS[::-1]),
                "ties": ~strict,
                "gap": gap,
                "lead": lead,
                "goal": goal,
            }
    geometry = {k: s.r.turns(fetch("turns", k)) for k in plan.CONTROLS}
    check(
        np.array_equal(
            fetch("turns", "core")[:, :, 0, 0], fetch("turns", "back")[:, ::-1, 0, 0]
        ),
        "peer rescue distance",
    )
    logits = {
        state: {k: fetch("reader", state, k) for k in plan.READERS}
        for state in plan.STATES
    }
    other = {state: fetch("reader", state, "other", 1) for state in plan.STATES}
    return {
        **(
            {
                "step": fetch("step"),
                "match": fetch("match"),
                "norms": {
                    k: np.sqrt(fetch("turns", k)[:, :, 0, 0]) for k in ("core", "match")
                },
            }
            if displacements
            else {}
        ),
        "arms": stats,
        "eligible": s.r.base.cube.prev.prev.eligibility(stats[p.NATIVE]),
        "geometry": geometry,
        "asked": requested,
        "coeff": fetch("coefficient"),
        "logits": logits,
        "other": other,
    }


def offset(clean, edited, mode):
    shift = edited[0] - clean[0]
    if mode == "raw":
        return edited
    if mode == "anchor":
        anchored = edited - shift
        check(np.array_equal(anchored[0], clean[0]), "anchored baseline")
        return anchored
    check(mode == "bias", "reader method")
    return clean + shift


def read(frame, key, method, states=p.STATES, baselines=HELD[:2]):
    def get(mode):
        return np.stack([frame["logits"][s][mode] for s in states])

    chosen = offset(get("original"), get(key), method)
    other = np.stack([frame["other"][s] for s in states])
    b, d = chosen[..., 0], chosen[..., 1]
    hi, lo = np.maximum(b, d), np.minimum(b, d)
    goal = np.stack((b[:, :, 0], d[:, :, 1]), axis=-1)
    alt = np.stack((d[:, :, 0], b[:, :, 1]), axis=-1)
    correct = goal > np.maximum(alt, other)
    orig = frame["arms"][p.NATIVE]["C"]
    changed = orig & (alt > np.maximum(goal, other))
    output = {
        "gap": goal - alt,
        "C": correct,
        "T": changed,
        "other": other > hi,
        "ties": (other == hi) | ((lo == hi) & (hi >= other)),
        "lead": goal - np.maximum(alt, other),
    }
    if frame["asked"]:
        check(
            np.all(
                correct.astype(int)
                + (alt > np.maximum(goal, other))
                + output["ties"]
                + output["other"]
                == 1
            ),
            "partition",
        )
        if key == "original":
            for j, k in enumerate(baselines):
                for metric in ("gap", "C", "T", "lead"):
                    check(
                        np.array_equal(output[metric][j], frame["arms"][k][metric]),
                        "raw choice",
                    )
    else:
        # Among clean successes the unchanged third candidate is the correct answer.
        output["lost"] = orig & (hi[0] >= frame["arms"][p.NATIVE]["goal"])
    return output
