"""Descriptive follow-up. Check destination tokens across all four residual/write corners."""

import json
from collections import Counter

from experiments.cale import pivot_quince as p
from experiments.cale import pivot_quince_data as data
from experiments.cale.causal_stats import check


def classify(rows, truth, peer):
    # Host, changed write, changed bypass, changed bypass and write.
    ids = [int(v[5]) for v in rows]
    strict = all(v[7] > v[8] for v in rows)
    by_z = ids == [truth, truth, peer, peer]
    by_w = ids == [truth, peer, truth, peer]
    stable = ids == [truth] * 4
    return {
        "n": 1,
        "residual_rule": int(by_z),
        "strict_residual_rule": int(by_z and strict),
        "write_rule": int(by_w),
        "strict_write_rule": int(by_w and strict),
        "all_correct": int(stable),
        "all_strict": int(stable and strict),
        "truth": int(ids[0] == truth),
        "peer_on_skip": int(ids[2] == peer),
        "peer_on_joint": int(ids[3] == peer),
        "rescue_residual_first": int(ids[1] == truth and ids[3] != truth),
        "rescue_write_first": int(ids[2] == truth and ids[3] != truth),
    }


def summarize(root=p.ROOT):
    jobs, meta = data.load(root)
    report = json.loads((root / "pivot-quince.json").read_bytes())
    check(
        meta["hashes"] == report["hashes"] and report["spec"] == p.spec(),
        "study source",
    )
    out = {}
    for g, label in enumerate(p.PANELS):
        for cue in ("first", "last"):
            counts = Counter()
            for i in range(g * 8 + int(cue == "last"), g * 8 + 8, 2):
                for j, job in enumerate(jobs):
                    cases = p.pairs()[96 * g + j : 96 * g + 96 : 3]
                    z = job[i]["routes"]
                    for n in range(64):
                        word = cases[n // 2][n % 2]
                        peer = ord(cases[n // 2][1 - n % 2][-1]) - 33
                        truth = ord(word[0 if cue == "first" else -1]) - 33
                        rows = [z["joint"]["scores"]["host"][n]]
                        rows.extend(
                            z[k]["scores"]["source"][n]
                            for k in ("write", "skip", "joint")
                        )
                        counts.update(classify(rows, truth, peer))
            ref = report["panels"][f"{label}.{cue}.joint.all"]
            check(
                counts["n"] == ref["n"] == 768
                and counts["truth"] == ref["after"]["correct"][0],
                "same endpoints",
            )
            out[label + "." + cue] = dict(counts)
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
