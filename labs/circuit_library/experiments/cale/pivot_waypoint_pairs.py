"""Post hoc paired decision reversals and margin transport, never a new pass gate."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_data as data
from experiments.cale.causal_stats import check


def transport(x, edits):
    """Group-specific transfer. The input is a gap with shape (wording, item)."""
    check(x.shape[0] == 2 and edits.shape == x.shape, "paired vector")
    desired = x[::-1] - x
    moved = edits - x
    power = float(np.square(desired).sum())
    if not power:
        return {"scale": None, "remaining": None, "agreement": None}
    return {
        "scale": float(np.sum(desired * moved)) / power,
        "remaining": float(np.sqrt(np.sum((moved - desired) ** 2) / power)),
        "agreement": float(np.mean(np.abs(moved - desired) < np.abs(desired))),
    }


def inspect(original, edited):
    check(
        original.shape == edited.shape
        and original.ndim == 3
        and original.shape[0] == 2,
        "shape",
    )
    native = data.wins(original)
    after = data.wins(edited)
    one = native.sum(0) == 1
    both = native.all(0)
    neither = ~native.any(0)
    new_loss = native & ~after
    new_win = ~native & after
    changed = native != after
    scores = {
        "pairs": len(one),
        "one": int(one.sum()),
        "both": int(both.sum()),
        "neither": int(neither.sum()),
        "lost": int(new_loss.sum()),
        "gained": int(new_win.sum()),
        "wrongToRight": int(new_win[:, one].sum()),
        "rightToWrong": int(new_loss[:, one].sum()),
        "bothDirections": int(changed[:, one].all(0).sum()),
        "neitherDirection": int((~changed[:, one].any(0)).sum()),
        "lostFromBoth": int(new_loss[:, both].sum()),
        "gainedFromNeither": int(new_win[:, neither].sum()),
    }
    check(
        scores["lost"] == scores["rightToWrong"] + scores["lostFromBoth"]
        and scores["gained"] == scores["wrongToRight"] + scores["gainedFromNeither"]
        and scores["rightToWrong"] + scores["wrongToRight"]
        == scores["one"] + scores["bothDirections"] - scores["neitherDirection"],
        "decision conservation",
    )
    for metric, col in zip(p.OUTCOMES, (1, 6, 7), strict=True):
        keep = np.ones_like(both) if col == 1 else both
        scores[metric] = transport(
            *[(s[:, :, 0] - s[:, :, col])[:, keep] for s in (original, edited)]
        )
    return scores


def offsets(y, ids):
    # Orient each list from the requested end. Index 1 is always its neighbor.
    check(
        ids.shape == (y.shape[1], 6)
        and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(),
        "six distinct IDs",
    )
    unique = y[:, :, 4] > y[:, :, 5]
    match = ids[None, :, :] == y[:, :, 2:3]
    hit = data.wins(y)
    check(np.array_equal(match[:, :, 0] & unique, hit), "correct end")
    near = match[:, :, 1] & unique
    return {
        "near": near,
        "far": match[:, :, 5] & unique,
        "otherInterior": match[:, :, 2:5].any(2) & unique,
        "outside": ~match.any(2) & unique,
        "tied": ~unique,
    }


def mistakes(home, edited, ids):
    before, after = offsets(home, ids), offsets(edited, ids)
    lost = data.wins(home) & ~data.wins(edited)
    gained = ~data.wins(home) & data.wins(edited)
    by_cue = {}
    for cue in (0, 1):
        mask = np.arange(len(ids)) // 192 % 2 == cue
        by_cue[("first", "last")[cue]] = {
            key: [
                int(v[:, mask].sum())
                for v in (before[key], before[key] & gained, after[key] & lost)
            ]
            for key in before
        }
    return by_cue


def measure(groups, names, ids):
    a = np.concatenate(groups, axis=2)
    check(a.shape == (2, len(names), 1536, 8), "unequal pairs")
    home = a[:, 0]
    ids = np.concatenate(ids)
    return {
        k: dict(inspect(home, a[:, j]), errors=mistakes(home, a[:, j], ids))
        for j, k in enumerate(names)
    }


def run(root=p.ROOT, *, isolated=True):
    values = []
    for j in range(2):
        part = p.Shard(j)
        if isolated:
            live, jobs, meta = data.traces(root, part)
        else:
            _, jobs, meta = data.original(root, part)
        ids = []
        raw = []
        paths = []
        for b in (0, 1):
            for c in (0, 2):
                for q in (0, 1):
                    i = b * 12 + c * 4 + q
                    ix = (i, i + 2)
                    seq = np.array(
                        [
                            [ord(c) - 33 for c in word]
                            for pair in part.words(i)
                            for word in pair
                        ]
                    )
                    ids.append(seq if q == 0 else seq[:, ::-1])
                    raw.append(
                        np.stack(
                            [
                                data.join(
                                    [np.asarray(a[k]["scores"]) for a in jobs]
                                ).reshape(len(data.LABELS), 192, 8)
                                for k in ix
                            ]
                        )
                    )
                    if isolated:
                        paths.append(
                            np.stack(
                                [
                                    data.join([a[k][:, 0] for a in live])
                                    .reshape(len(p.ARMS), 192, 8)
                                    .astype(float)
                                    for k in ix
                                ]
                            )
                        )
        item = {"sources": meta["hashes"], "direct": measure(raw, data.LABELS, ids)}
        if isolated:
            item["live"] = measure(paths, p.ARMS, ids)
        values.append(item)
    return {"postHoc": True, "contexts": values}


if __name__ == "__main__":
    result = run()
    full.atomic(
        p.ROOT / "pivot-waypoint-pairs.json",
        json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n",
    )
    for ctx in result["contexts"]:
        print(
            "asymmetric",
            ctx["direct"]["native"]["one"],
            "shared wins",
            ctx["direct"]["native"]["both"],
        )
