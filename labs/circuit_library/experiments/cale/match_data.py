"""Check every answer, edit, control and replay before testing the signed predictions."""

import json
from functools import lru_cache

import numpy as np

from experiments.cale import flank_baseline as baseline
from experiments.cale import lab_plan, preflight
from experiments.cale import match_plan as p
from experiments.cale.causal_stats import check


def native():
    check(p.unique() == 8592, "list overlap")
    return {k: baseline.confirm(k, p) for k in p.COHORTS}


def key(layout, arm):
    check(layout in p.LAYOUTS and arm in p.ARMS, "bad layout")
    return (
        ("lock." if layout.startswith("lock") else "live.")
        + arm
        + (".fixed" if layout.endswith("fixed") else "")
    )


@lru_cache(maxsize=4)
def source(seed):
    rows = p.generate(seed)
    values, refs = baseline.reference(p.ROOT / p.SEEDS[seed], p, rows)
    pred = p.predictions(rows)
    return rows, values, refs, pred


def rotations(obj, n):
    a = np.asarray(obj["length"])
    b = np.asarray(obj["cos"])
    check(
        a.shape == (8, n)
        and b.shape == (2, 8, n)
        and np.isfinite(a).all()
        and (a >= 0).all()
        and (abs(b) <= 1 + 1e-9).all()
        and 0 <= obj["error"] <= 1e-9,
        "rotation",
    )
    return a


def cosines(observations):
    # Cosine has no meaning on an exactly unchanged token.
    active = np.asarray([v["length"] for v in observations]) > 0
    both = np.stack([v["cos"] for v in observations], axis=1)[:, active]
    return {
        "tokens": int(active.sum()),
        "mean": both.mean(1).tolist() if active.any() else None,
        "max_abs": abs(both).max(1).tolist() if active.any() else None,
    }


def audit_trace(logs, n):
    check(len(logs) == 64, "trace count")
    errors = [v["edit"]["error"] for v in logs]
    size = np.stack([rotations(v["edit"], n) for v in logs])
    q = {
        "zero_rows": int((size.max(-1) == 0).sum()),
        "edit_cos": cosines([v["edit"] for v in logs]),
        "mean": size.mean((0, 1)).tolist(),
    }
    for layout in ("live", "lock"):
        changed = []
        for v in logs:
            a = v[layout]
            block = rotations(a["block"], n)
            check(
                np.array_equal(block, rotations(a["keep"], n)), "opposite displacements"
            )
            errors.extend([a["block"]["error"], a["keep"]["error"]])
            changed.extend(a["outside"])
        check(
            len(changed) == 512 and min(changed) >= 0 and max(changed) <= 94 - n,
            "complement count",
        )
        q[layout] = {
            "changed": sum(int(v > 0) for v in changed),
            "block_cos": cosines([v[layout]["block"] for v in logs]),
            "keep_cos": cosines([v[layout]["keep"] for v in logs]),
            "mean": float(np.mean(changed)),
        }
    q["max_error"] = max(errors)
    return q


def validate(x, donor):
    for layout in p.LAYOUTS:
        check(
            np.array_equal(x[key(layout, "rescue")], x[key(layout, "edit")])
            and np.array_equal(x[key(layout, "revert")], x["base"]),
            "incomplete replay",
        )
        if donor == "outside":
            for k in p.ARMS:
                if k != "other":
                    check(
                        np.array_equal(x[key(layout, k)][:, 0], x["base"][:, 0]),
                        "future leak",
                    )


def half(seed, mode):
    rows, base, hashes, pred = source(seed)
    folder = p.ROOT / p.SEEDS[seed]
    out = np.full((len(p.KEYS), 1536, 4), np.nan)
    refs = []
    donor, site = mode.split("-")
    for j in range(3):
        trial = preflight.read(folder / f"trial-{mode}-{j}.json")
        ids = [i for i, v in enumerate(rows) if v["block"] % 3 == j]
        check(
            trial["reference"] == hashes[j]
            and trial["seed"] == seed
            and trial["job"] == j
            and trial["mode"] == mode
            and trial["ids"] == [rows[i]["id"] for i in ids]
            and trial["keys"] == p.KEYS
            and trial["rules"] == p.SIGNED[seed],
            "wrong output",
        )
        values = np.asarray(trial["scores"])
        check(
            values.shape == (53, 512, 4) and np.array_equal(values[0], base[ids]),
            "native rerun",
        )
        out[:, ids] = values
        times = [0, *trial["layers"], trial["seconds"]]
        check(len(times) == 6 and min(np.diff(times)) >= 0, "timing")
        refs.append(
            {
                "trial": lab_plan.digest(trial),
                "reference": hashes[j],
                "seconds": times[-1],
                "trace": audit_trace(
                    trial["logs"], len(p.positions(rows[0], site)["target"])
                ),
            }
        )
    check(np.isfinite(out).all(), "incomplete scores")
    x = dict(zip(p.KEYS, out.reshape(53, 48, 2, 16, 4), strict=True))
    validate(x, donor)
    return x, refs, pred


def gather(group, mode, base):
    pieces = [half(s, mode) for s in p.COHORTS[group]]
    refs = [ref for _, logs, _ in pieces for ref in logs]
    check([a["reference"] for a in refs] == base["references"], "native files changed")
    x = {k: np.concatenate([v[k] for v, _, _ in pieces]) for k in p.KEYS}
    truth = np.array([v["truth"] for _, _, v in pieces]).reshape(96, 2, 16)
    rival = np.array([v["rival"] for _, _, v in pieces]).reshape(96, 2, 16)
    forecast = np.array([v["winner"][mode] for _, _, v in pieces]).reshape(96, 2, 16)
    d = mode.split("-")[0]
    ix = np.arange(16) ^ p.MASKS[d]
    check(
        np.array_equal(truth[..., ix], rival if d in ("letter", "number") else truth),
        "donor truth",
    )
    x["donor"] = x["base"][:, :, ix]
    return x, (truth, rival, forecast), refs


if __name__ == "__main__":
    print(json.dumps(native(), indent=2, allow_nan=False))
