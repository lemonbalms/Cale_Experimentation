"""Re-derive all L39 directional effects, complementary controls and shared item gates."""

import json
from pathlib import Path

from experiments.cale import causal_bypass as p
from experiments.cale import preflight
from experiments.cale import ramp_audit as prev
from experiments.cale import region_audit as r
from experiments.cale.causal_stats import check

CURRENT = ("bypass", "rebypass")


def history():
    seen = prev.history()
    for key in prev.CURRENT:
        r.include(seen, r.experiment(key).rows())
    check(len(seen) == 4704, "earlier studies")
    return seen


def reconstruct(v, k):
    if "over_" in k:
        rev, term = k.split("over_")
        other = "attn" if term == "skip" else "skip"
        a, b = (rev + other, rev + term) if rev else (term, other)
        return v[a] - v[b], [v[a + s] - v[b + s] for s in ("_rot1", "_rot2")]
    if "undo_" in k:
        rev, term = k.split("undo_")
        start = "cut" if rev else "last"
        sign = 1 if rev else -1
        y = rev + ("attn" if term == "skip" else "skip")
    else:
        start = "via" if k in ("cut", "rattn", "rskip") else "base"
        sign = 1 if start == "base" else -1
        y = k
    return sign * (v[y] - v[start]), [
        sign * (v[k + s] - v[start]) for s in ("_rot1", "_rot2")
    ]


def balanced(ids):
    return any(i < 24 for i in ids) and any(i >= 24 for i in ids)


def verify(frame, rec, ans, j):
    def common(names):
        return sorted(
            i for i in range(48) if all(i in frame["moves"][k]["strict"] for k in names)
        )

    path = ["via", "last", "cut"]
    group = common(path)
    whole = common(["all", *path])
    main = all(frame["strict"][key] for key in ["all", *path]) and balanced(group)
    transfer = {
        "passes": main,
        "full": main and balanced(whole),
        "shared": group,
        "whole": whole,
    }
    check(transfer == rec["transfer"], "original path")
    branches = {}
    for term, other in (("skip", "attn"), ("attn", "skip")):
        shared = common([*path, term, "r" + term])
        sent = (
            main
            and balanced(shared)
            and frame["strict"][term]
            and frame["strict"]["r" + term]
        )
        restored = []
        for i in shared:
            ok = True
            for e in range(2):
                for s in range(2):
                    for tag, idx in (
                        (other, 3 * s),
                        ("r" + other, 3 - 3 * s),
                        ("undo_" + term + "_rot1", 3 - 3 * s),
                        ("undo_" + term + "_rot2", 3 - 3 * s),
                        ("rundo_" + term + "_rot1", 3 * s),
                        ("rundo_" + term + "_rot2", 3 * s),
                    ):
                        ok &= ans[j, e, s, tag][i] == idx
            if ok:
                restored.append(i)
        all_seen = [i for i in restored if i in whole]
        both = frame["both"]
        back = (
            sent
            and balanced(restored)
            and both["undo_" + term]
            and both["rundo_" + term]
        )
        branches[term] = {
            "joint": shared,
            "undo": restored,
            "whole": all_seen,
            "transfer": sent,
            "reversible": back,
            "full": back and balanced(all_seen),
            "dominates": back and both["over_" + term] and both["rover_" + term],
        }
    check(rec["branches"] == branches, "branch identification")
    for key, t in rec["agreements"].items():
        for ref, n in t.items():
            check(
                n
                == sum(
                    ans[j, e, s, key][i] == ans[j, e, s, ref][i]
                    for e in (0, 1)
                    for s in (0, 1)
                    for i in range(48)
                ),
                "hybrid answers",
            )
    frame.update(transfer=transfer, branches=branches)


def audit(root):
    check(len(p.TESTS) == 16 and p.MULTIPLICITY == 64, "comparison count")
    data = r.audit(root, CURRENT, p, reconstruct, history())
    for key in CURRENT:
        m = r.experiment(key)
        folder = root / m.NAME
        report = preflight.read(folder / "report.json")
        rows, z, _ = r.a.report.base.raw(
            folder, m, r.experiment(key + "_report").FROZEN
        )
        check(z["reset"] == z["base"] and z["open"] == z["via"], "reopening")
        ans, _, _ = r.a.collect(rows, z, report)
        for j, t in enumerate(report["tests"]):
            verify(data["trials"][m.NAME]["frames"][j], t, ans, j)
    for j, q in enumerate(data["replication"]):
        records = [trial["frames"][j] for trial in data["trials"].values()]
        q["path"] = {
            k: all(f["transfer"][k] for f in records) for k in ("passes", "full")
        }
        q["terms"] = {
            k: [
                name
                for name in ("skip", "attn")
                if all(f["branches"][name][k] for f in records)
            ]
            for k in ("transfer", "reversible", "dominates", "full")
        }
    return data


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2))
