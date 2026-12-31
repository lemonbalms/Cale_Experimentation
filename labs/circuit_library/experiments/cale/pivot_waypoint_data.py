"""Check every shard and reconstruct unrestricted vocabulary decisions."""

import json

import numpy as np

from experiments.cale import full
from experiments.cale import pivot_strait_report as core
from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_verify as verify
from experiments.cale.causal_stats import check

LABELS = ("native", *(str(layer) + "." + s for layer, s in p.PATCHES))
WIDTH = len(p.CUES) * len(p.ARMS)


def original(root, part):
    jobs = []
    hashes = {}
    first = None
    folder = root / f"pivot-{702 + part.part}"
    for job in range(3):
        record, digest = verify.prefix(root, part, job)
        hashes[f"prefix-{job}.json"] = digest
        ref = {
            k: record[k]
            for k in (
                "spec",
                "projection",
                "ranking",
                "factors",
                "weights",
                "source",
                "prior",
            )
        }
        if first is None:
            first = ref
        check(first == ref, "common prefix")
        jobs.append(record["rows"])
    return folder, jobs, dict(first, hashes=hashes)


def traces(root, part):
    folder, jobs, meta = original(root, part)
    seals = meta["hashes"]
    out = []
    for job, records in enumerate(jobs):
        path = folder / f"trace-{job}.json"
        raw = path.read_bytes()
        seals[path.name] = verify.sha(raw)
        trace = json.loads(raw)
        saved = json.loads((root / f"pivot-638/trace-{job}.json").read_bytes())
        anchor = json.loads((root / "pivot-tributary.json").read_bytes())
        check(
            verify.sha((root / f"pivot-638/trace-{job}.json").read_bytes())
            == anchor["hashes"][path.name]
            and all(trace[k] == saved[k] for k in ("vocabulary", "weights"))
            and trace["prefix"] == seals[f"prefix-{job}.json"]
            and trace["job"] == job
            and trace["tokens"] == verify.TOKENS[part.part][job]
            and all(trace[k] == meta[k] for k in ("projection", "factors", "spec"))
            and trace["states"] == WIDTH
            and trace["width"] == 64
            and len(trace["groups"]) == 6
            and set(trace["packs"]) == {"6Q", "6G", "7Q", "7G"}
            and all(verify.valid(v) for v in trace["packs"].values()),
            "trace identity",
        )
        if job == 0:
            meta["packs"] = trace["packs"]
        check(meta["packs"] == trace["packs"], "QG source")
        rows = []
        for n, entry in enumerate(trace["groups"]):
            start = n * 4
            path = folder / f"live-{job}-{start}.npz"
            digest = verify.sha(path.read_bytes())
            seals[path.name] = digest
            posts = entry["post"]
            check(
                entry["first"] == start
                and entry["hash"] == digest
                and len(posts) == 4
                and posts[:2] == posts[2:]
                and all(verify.valid(v) for v in posts),
                "reciprocal source",
            )
            with np.load(path, allow_pickle=False) as live:
                check(live.files == ["scores"], "numeric records")
                values = live["scores"]
            check(
                values.shape == (4, WIDTH, 64, 8) and values.dtype == np.float32,
                "live shape",
            )
            for row, y in zip(records[start : start + 4], values, strict=True):
                verify.scores(y, np.asarray(row["ids"]))
                check(np.array_equal(y[0], row["scores"][0]), "native logits")
                rows.append(y.reshape(len(p.ARMS), len(p.CUES), 64, 8))
        out.append(rows)
    return out, jobs, meta


def join(arrays):
    # Job j processes every third stem, each with two placements.
    a = np.stack(arrays)
    check(a.shape[0] == 3 and a.shape[-2:] == (64, 8), "interleave")
    return np.moveaxis(a.reshape((3, *a.shape[1:-2], 32, 2, 8)), 0, -3).reshape(
        (*a.shape[1:-2], 96, 2, 8)
    )


def wins(scores):
    return (scores[..., 0] == scores[..., 4]) & (scores[..., 4] > scores[..., 5])


def placement(y):
    m = core.old.metrics(y)
    return {
        "ok": core.old.prev.prior.eligible(m),
        "wins": int(m[:, 3].sum()),
        "quarterWins": (m[:, 2].reshape(4, 24) > 0).sum(1).tolist(),
        "margin": m[:, 2].reshape(4, 24).mean(1).tolist(),
    }


def transition(y):
    # Each arm has exactly the same denominator and source instances.
    a = wins(y[:1])
    b = wins(y)
    lost = a & ~b
    tied = y[..., 4] == y[..., 5]
    s = {
        "won": b,
        "lost": lost,
        "gained": ~a & b,
        "tiedLoss": lost & tied,
        "stillAboveOtherEnd": lost & (y[..., 0] > y[..., 1]),
        "endLoss": lost & (y[..., 1] == y[..., 4]) & ~tied,
        "runnerLoss": lost & (y[..., 2] == y[:1, ..., 3]) & ~tied,
    }
    x = y[..., 0] - y[..., 1]
    return {
        **{k: np.sum(v, axis=(-2, -1)) for k, v in s.items()},
        "endSum": x.sum(axis=(-2, -1)),
        "n": np.full(len(y), np.prod(y.shape[1:3])),
    }


def events(records, names):
    check(records and len(set(names)) == len(names), "events")
    sums = {k: np.sum([s[k] for s in records], axis=0) for k in records[0]}
    result = {}
    for i, name in enumerate(names):
        t = {k: v[i].item() for k, v in sums.items()}
        t["endShift"] = (t.pop("endSum") - sums["endSum"][0].item()) / t["n"]
        check(t["won"] == sums["won"][0] + t["gained"] - t["lost"], "rank conservation")
        result[name] = t
    return result


def unrestricted(root, part):
    _, jobs, meta = original(root, part)
    rows = []
    groups = {True: [], False: []}
    for i in range(p.CELLS):
        b, c, w, q = part.indices(i)
        y = join([np.array(job[i]["scores"]) for job in jobs])
        groups[c != 1].append(transition(y))
        rows.append(
            {
                "block": b,
                "panel": c,
                "wording": w,
                "cue": q,
                "original": [placement(y[0, :, z]) for z in (0, 1)],
                "events": events([transition(y)], LABELS),
            }
        )
    return {
        "meta": meta,
        "rows": rows,
        "unequal": events(groups[True], LABELS),
        "equal": events(groups[False], LABELS),
    }


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        part = p.Shard(int(arg))
        data = unrestricted(p.ROOT, part)
        path = p.ROOT / f"pivot-waypoint-{part.part}-direct.json"
        full.atomic(
            path,
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n",
        )
        print(
            part.part,
            "eligible",
            sum(x["ok"] for r in data["rows"] for x in r["original"]),
            "native",
            data["unequal"]["native"],
        )
