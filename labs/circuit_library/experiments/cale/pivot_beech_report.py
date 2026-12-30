"""Analyze sign transfer, direction and size, and original strict answer changes."""

import json

import numpy as np

from experiments.cale import pivot_beech as p
from experiments.cale import pivot_beech_data as data
from experiments.cale import pivot_beech_effects as e
from experiments.cale import pivot_beech_operands as operands
from experiments.cale import pivot_oak_report as oak
from experiments.cale.causal_stats import check


def decisions(passed, group, k):
    a, b, parts = (passed[f"{group}.{k}.{q}"] for q in ("first", "last", "split"))

    def verdict(metric):
        result = {}
        for q, direction, other, host in (
            (a, "pos", "neg", "first"),
            (b, "neg", "pos", "last"),
        ):
            result[host] = (
                q["pair"][metric][direction] and q["remove"][metric][direction]
            )
            result[host + "_foreign"] = q["foreign"][metric][other]
        result["both"] = result["first"] and result["last"]
        result["tracks_donor"] = (
            result["both"] and result["first_foreign"] and result["last_foreign"]
        )
        result["donor_larger"] = (
            parts["donor"][metric]["pos"] and parts["donor_over_host"][metric]["pos"]
        )
        return result

    return {
        "sensitivity": verdict("S"),
        "native": {
            key: {
                q: {metric: zz[q][metric] for metric in e.METRICS[1:]}
                for q in (
                    "pair",
                    "remove",
                    "foreign",
                    *(("repair",) if k == "pulse" else ()),
                )
            }
            for key, zz in (("first", a), ("last", b))
        },
    }


def consistency(left, right):
    # Descriptive counts for the same stem in every formulation. No new tests.
    output = {}
    for name in ("58", "82", "pair", "foreign"):
        orientation = -1 if name == "foreign" else 1
        for reading in ("C", "S"):
            stages = {}
            agree = []
            for part in ("ideal.", "down.", "frozen.", "mixed.", ""):
                key = name + "." + part + reading
                flags = np.stack(
                    [
                        (a[key] * orientation > 0) & (b[key] * orientation < 0)
                        for a, b in zip(left, right, strict=True)
                    ]
                )
                stages[part.rstrip(".") or "actual"] = [
                    int(flags.all(0).sum()),
                    int(flags.sum()),
                ]
                agree.append(flags)
            output[name + "." + reading] = {
                **stages,
                "all_stages": int(np.stack(agree).all((0, 1)).sum()),
            }
    for ch in ("58", "82"):
        for field in ("act", "up", "product"):
            key = ch + "." + field
            opposite = np.stack(
                [a[key] * b[key] < 0 for a, b in zip(left, right, strict=True)]
            )
            output[key] = [int(opposite.all(0).sum()), int(opposite.sum())]
    return output


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    columns = np.array(meta["columns"])
    frames, cohorts, trials = {}, {}, {}
    for i in range(0, 24, 2):
        group = p.PANELS[i // 8]
        word = ".".join(p.FRAMES[i % 8][:2])
        trials.setdefault(group + ".operands", []).append(operands.summarize(jobs, i))
        pair = [data.context(jobs, j) for j in (i, i + 1)]
        valid = meta["geometry"]["matched"] and all(x["valid"] for _, x in pair)
        frames[group + "." + word] = frame = {"cues": {}, "split": {}}
        sources = {}
        for j, (truth, base) in enumerate(pair, i):
            cue = p.FRAMES[j % 8][-1]
            info = {"base": base, "arms": {}, "doses": {}}
            frame["cues"][cue] = info
            sources[cue] = {}
            for k in p.DOSES:
                current = [
                    e.panel(jobs, j, k + sx, truth, columns)
                    for sx in ("", ".plus", ".minus")
                ]
                sources[cue][k] = current
                stat, trace = e.evaluate(current, data.geometry(jobs, j, k), valid)
                tag = f"{group}.{k}.{cue}"
                info["arms"][k] = stat
                cohorts.setdefault(tag, []).append(stat["effects"])
                trials.setdefault(tag, []).append(trace)
            for left, right in (
                ("pulse", "reverse"),
                ("core", "cross"),
                ("pulse", "core"),
            ):
                key = left + "_" + right
                effect = [
                    a["effects"]["pair"] - b["effects"]["pair"]
                    for a, b in zip(
                        sources[cue][left], sources[cue][right], strict=True
                    )
                ]
                ready = all(
                    info["arms"][k]["effects"]["pair"]["S"]["valid"]
                    for k in (left, right)
                )
                info["doses"][key] = e.test_effect(*effect, {}, ready)
                trials.setdefault(group + ".doses." + cue + "." + key, []).append(
                    {metric: effect[0][:, col] for col, metric in enumerate(e.METRICS)}
                )
            cohorts.setdefault(group + ".doses." + cue, []).append(info["doses"])
        for k in p.DOSES:
            both = [sources[cue][k] for cue in ("first", "last")]
            gates = all(
                rec["arms"][k]["effects"][name]["S"]["valid"]
                for rec in frame["cues"].values()
                for name in ("pair", "foreign")
            )
            split, t = e.split(both, gates)
            frame["split"][k] = split
            tag = f"{group}.{k}.split"
            cohorts.setdefault(tag, []).append(split)
            trials.setdefault(tag, []).append(t)
    count = oak.tally(frames)
    check(
        count == 45888 and count <= p.FAMILY and len(frames) == 12,
        "planned comparisons",
    )
    passed = {k: e.combine(v) for k, v in cohorts.items()}
    verdict = {
        group: {k: decisions(passed, group, k) for k in p.DOSES} for group in p.PANELS
    }
    return {
        **meta,
        "count": count,
        "descriptive": {
            f"{group}.{dose}": consistency(
                trials[f"{group}.{dose}.first"], trials[f"{group}.{dose}.last"]
            )
            for group in p.PANELS
            for dose in p.DOSES
        },
        "frames": frames,
        "passed": passed,
        "verdict": verdict,
        "intervals": {k: e.intervals(v) for k, v in trials.items()},
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
