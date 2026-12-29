"""Summarize unseen-list exchanges separately from native eligibility."""

import numpy as np

from experiments.cale import causal_phrases as p
from experiments.cale import causal_writeparts_report as prior
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "c2feb9ee62eb8b83999a70baa2fbd226c41f83b332e2f082d952055bb8404406"


def raw(out, module, frozen):
    rows = module.rows()
    rules = module.contract_for(rows, module.RULES)
    check(
        preflight.read(out / "rules.json") == rules
        and lab_plan.digest(rules) == frozen,
        "protocol",
    )
    z = {k: {} for k in module.ARMS}
    traces = []
    locations = {}
    for i in range(3):
        subset = [r for r in rows if r["block"] % 3 == i]
        d = preflight.read(out / f"part-{i}.json")
        check(
            d["rules"] == frozen
            and d["rows"] == lab_plan.digest(subset)
            and set(d["scores"]) == set(z),
            "shard identity",
        )
        for k, data in d["scores"].items():
            prior.a.old.gate.correct(subset, data)
            z[k].update(data)
        for item in d["diagnostics"]:
            check(
                len(item["ids"]) == p.BATCH
                and len(item["offsets"]) == p.BATCH
                and set(item["edits"]) == set(module.EDITS),
                "batch",
            )
            for rid, (j, n, lo, hi) in zip(item["ids"], item["offsets"], strict=True):
                check(
                    rid not in locations
                    and 0 < j < lo
                    and lo == n - 56
                    and hi == n - 13,
                    "offsets",
                )
                locations[rid] = [j, lo, hi, n]
            traces.append(item)
    check(z["base"] == z["rebuild"] == z["replay"] == z["noop"], "restore")
    paired = {(r["id"], s["id"]) for r, s in zip(rows[::2], rows[1::2], strict=True)}
    used = {
        (r, s)
        for t in traces
        for r, s in zip(t["ids"][::2], t["ids"][1::2], strict=True)
    }
    check(
        len(locations) == len(rows)
        and used == paired
        and all(locations[u] == locations[v] for u, v in used),
        "swap pairing",
    )
    check(
        lab_plan.digest([locations[r["id"]] for r in rows[::2]]) == module.SITES,
        "sites",
    )
    edits = {}
    for k in module.EDITS:
        stats = [t["edits"][k] for t in traces]
        size = np.asarray([t["size"] for t in stats])
        check(
            size.shape == (len(traces), p.BATCH)
            and np.isfinite(size).all()
            and (size >= 0).all(),
            "magnitude",
        )
        edits[k] = {"length": prior.a.describe(size), "zeros": int((size == 0).sum())}
        for r in p.ROT:
            edits[k][r] = {}
            for name in ("error", "cos", "fixed"):
                x = np.asarray([t[r][name] for t in stats])
                limit = 1e-9 if name == "error" else 1 + 1e-9
                check(x.shape == size.shape and (abs(x) <= limit).all(), "rotation")
                edits[k][r][name] = prior.a.describe(x)
    return rows, z, edits


def values(rows, z, frames_used=p.prompts.ALL):
    gaps = {}
    winners = {}
    order = np.asarray([[r["options"].index(x) for x in r["list"]] for r in rows])
    frames = len(frames_used)
    shape = (48, frames, 2, 2)
    for i, r in enumerate(rows):
        check(
            (r["block"], frames_used.index(r["frame"]), r["ending"], r["suffix"])
            == np.unravel_index(i, shape),
            "order",
        )
    for k, x in z.items():
        scores = np.array([x[r["id"]] for r in rows])
        v = np.take_along_axis(scores, order, axis=1)
        top = v == v.max(1, keepdims=True)
        winners[k] = np.where(top.sum(1) == 1, v.argmax(1), 4).reshape(shape)
        gaps[k] = (v[:, 3] - v[:, 0]).reshape(shape)
    return gaps, winners


def select(native, *, frame_ids=p.prompts.ALL):
    frames = []
    eligible = []
    for j in frame_ids:
        m = native[:, j]
        counts = (m == 3).sum(0)
        room = int(np.minimum(counts, 48 - counts).min())
        opposite = (m[:, :, 0] == 0) & (m[:, :, 1] == 3)
        panels = opposite.reshape(2, 24, 2).sum(1)
        ok = room >= 5 and int(panels.min()) >= 2
        frames.append(
            {
                "correct": counts.tolist(),
                "pairs": panels.tolist(),
                "room": room,
                "eligible": ok,
            }
        )
        if ok:
            eligible.append((-room, -int(panels.min()), j))
    return {"frames": frames, "selected": min(eligible)[2] if eligible else None}


def swap_mask(w, k):
    base = w["base"]
    native = (base[..., 0] == 0) & (base[..., 1] == 3)
    flip = (w[k][..., 0] == 3) & (w[k][..., 1] == 0)
    unchanged = np.logical_and.reduce([(w[k + "_" + r] == base).all(-1) for r in p.ROT])
    return native, native & flip, native & flip & unchanged


def describe(w, edits=p.EDITS):
    out = {}
    for k in edits:
        out[k] = {}
        for label, ok in zip(
            ("native", "exchanged", "strict"), swap_mask(w, k), strict=True
        ):
            both = ok.all(2)
            out[k][label] = {
                "counts": ok.sum(0).tolist(),
                "both": both.reshape(2, 24, -1).sum(1).T.tolist(),
                "lists": [np.flatnonzero(x).tolist() for x in both.T],
            }
    return out


def report(out, module=p, frozen=FROZEN):
    rows, z, edits = raw(out, module, frozen)
    gap, w = values(rows, z)
    return {
        "rules": frozen,
        "scores": lab_plan.digest(z),
        "edits": edits,
        "native": select(w["base"]),
        "positions": {
            k: np.stack([(v == i).sum(0) for i in range(5)], axis=-1).tolist()
            for k, v in w.items()
        },
        "gap": {k: v.mean(0).tolist() for k, v in gap.items()},
        "exchange": describe(w),
    }


if __name__ == "__main__":
    prior.grid.p.basis.prior.cli.main(p.NAME, report)
