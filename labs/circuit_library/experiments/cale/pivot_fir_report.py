"""Reconstruct and summarize crossed operand interventions without pooling cues."""

import json

from experiments.cale import pivot_fir as p
from experiments.cale import pivot_fir_data as data
from experiments.cale import pivot_fir_effects as fx
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check

CUES = ("first", "last")


def total(rows):
    out = {}
    for arm in p.REPAIR:
        batch = [r["behavior"][arm] for r in rows]
        counts = {k: sum(x[k] for x in batch) for k in batch[0] if k != "paths"}
        counts["paths"] = [
            sum(path) for path in zip(*(x["paths"] for x in batch), strict=True)
        ]
        check(
            sum(counts["paths"]) == 384
            and counts["after"]
            == counts["live"] + counts["new_wins"] - counts["new_losses"],
            "behavior totals",
        )
        out[arm] = counts
    return out


def passing(rows):
    check(len(rows) == 4, "four expressions")
    return {
        key: {
            s: all(r["comparisons"][key]["verdict"][s] for r in rows)
            for s in ("pos", "neg")
        }
        for key in rows[0]["comparisons"]
    }


def verdict(tests):
    def follows(f, metric, sign):
        return all(
            tests[host][f"{base}.{f}.{q}.{metric}"][
                "pos" if ((host == "first") == (base == "self")) == sign else "neg"
            ]
            for host in CUES
            for base in data.SIDE
            for q in data.SIDE
        )

    results = {}
    for f, metrics in (
        ("82", ("P", "S", "C")),
        ("pair", ("S", "C")),
        ("58", ("P", "S", "C")),
    ):
        for metric in metrics:
            key = f + "." + metric
            decisions = {
                "positive_first": follows(f, metric, True),
                "negative_first": follows(f, metric, False),
            }
            if f != "58":
                decisions["dominates"] = {
                    part: {
                        s: all(
                            tests[host][f"part.{part}.{f}.{q}.{metric}"][s]
                            for host in CUES
                            for q in data.SIDE
                        )
                        for s in ("pos", "neg")
                    }
                    for split in fx.SPLIT
                    for part in split
                }
            results[key] = decisions
    repair = {}
    for cue in CUES:
        repair[cue] = {}
        for field in ("margin", "win", "both"):
            subset = ("margin", "win") if field == "both" else (field,)
            repair[cue][field] = [
                k
                for k in p.REPAIR
                if k not in ("z0m0", "z3m3")
                and all(tests[cue][k + "." + m]["pos"] for m in subset)
            ]
    return {"starts": results, "repair": repair}


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    frames, grouped, trials = {}, {}, {}
    for i in range(0, 24, 2):
        group = p.PANELS[i // 8]
        common = [data.context(jobs, j) for j in (i, i + 1)]
        matched = bool(
            meta["geometry"]["matched"] and all(r["valid"] for _, r in common)
        )
        for j, (truth, ref) in enumerate(common, i):
            v, r, cue = p.FRAMES[j % 8]
            tag = group + "." + cue
            frame, trace = fx.Frame(jobs, j, truth, matched).run()
            frame["base"] = ref
            grouped.setdefault(tag, []).append(frame)
            trials.setdefault(tag, []).append(trace)
            frames[f"{group}.{v}.{r}.{cue}"] = frame
    count = oak.tally(frames)
    check(
        count == 78432 and count <= p.FAMILY and len(frames) == 24, "registered family"
    )
    passed = {k: passing(batch) for k, batch in grouped.items()}
    judgments = {
        group: verdict({cue: passed[group + "." + cue] for cue in CUES})
        for group in p.PANELS
    }
    confirm = {
        cue: sorted(
            set(judgments["primary"]["repair"][cue]["both"])
            & set(judgments["repeat"]["repair"][cue]["both"])
        )
        for cue in CUES
    }
    return {
        **meta,
        "count": count,
        "frames": frames,
        "passed": passed,
        "verdict": judgments,
        "replicated_repairs": confirm,
        "opportunity": {
            k: [x["opportunity"] for x in rows] for k, rows in grouped.items()
        },
        "behavior": {k: total(v) for k, v in grouped.items()},
        "intervals": {k: fx.e.intervals(v, seed=p.SEED) for k, v in trials.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
