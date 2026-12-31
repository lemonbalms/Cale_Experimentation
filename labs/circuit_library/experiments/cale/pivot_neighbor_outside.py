"""Descriptive audit of output IDs outside a presented list across two cohorts."""

import json
from collections import Counter

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale import pivot_waypoint_data as earlier
from experiments.cale.causal_stats import check


def outside(word, token, target, unique):
    if not unique:
        return "tie"
    if token == ord(target) - 33:
        return "correct"
    if token in (ord(k) - 33 for k in word):
        return "inside"
    return chr(token + 33) if 32 <= token <= 57 else f"id-{token}"


def table(events):
    counts = Counter(key for _, key, _ in events)
    excluded = {"tie", "correct", "inside"}
    foreign = {k: v for k, v in counts.items() if k not in excluded}
    missing = [(s, key) for s, key, w in events if "U" not in w]
    return {
        "counts": dict(counts),
        "foreign": foreign,
        "outside": sum(foreign.values()),
        "n": len(events),
        "noU": len(missing),
        "uStems": len({s for s, k in missing if k == "U"}),
        "uBlocks": [sum(k == "U" and s // 96 == b for s, k in missing) for b in (0, 1)],
    }


def panel(root, old, context, source):
    design = p.prev if old else p
    part = design.Shard(context)
    labels = earlier.LABELS if old else p.DIRECT
    swap = labels.index("34.late" if old else "late")
    winner = 2 if old else 3
    model = (702 if old else 706) + context
    groups = {}
    for j in range(3):
        name = f"prefix-{j}.json"
        raw = (root / f"pivot-{model}" / name).read_bytes()
        check(verify.old.sha(raw) == source["hashes"][name], "digest")
        doc = json.loads(raw)
        check(
            doc["spec"] == source["spec"]
            and doc["job"] == j
            and doc["tokens"]
            == (verify.old.TOKENS if old else verify.TOKENS)[context][j],
            "binding",
        )
        for i, row in enumerate(doc["rows"]):
            b, c, w, q = part.indices(i)
            if c == 1:
                continue
            pairs = part.words(i)[j::3]
            for z, (token, scores) in enumerate(
                zip(row["ids"], zip(*row["scores"], strict=True), strict=True)
            ):
                word = pairs[z // 2][z % 2]
                target = word[q * 5]
                check(token[0] == ord(target) - 33, "word")
                k = b * 96 + 3 * (z // 2) + j
                for arm in (0, swap):
                    top = scores[arm]
                    result = outside(
                        word,
                        int(top[winner]),
                        target,
                        top[winner + 2] > top[winner + 3],
                    )
                    key = ".".join(
                        (
                            ("first", "last")[q],
                            ("list", "sequence")[w],
                            "joint" if arm else "native",
                        )
                    )
                    groups.setdefault(key, []).append((k, result, word))
    check(len(groups) == 8 and all(len(v) == 768 for v in groups.values()), "coverage")
    return {key: table(v) for key, v in groups.items()}


def run(root):
    a = json.loads((root / "pivot-waypoint.json").read_bytes())["sources"]
    b = [
        json.loads((root / f"pivot-neighbor-{i}-direct.json").read_bytes())["sources"]
        for i in (0, 1)
    ]
    out = {}
    for j in (0, 1):
        check(
            all(
                a[j][key] == b[j][key]
                for key in ("weights", "projection", "factors", "ranking")
            ),
            "checkpoint",
        )
        for old, source in [(True, a[j]), (False, b[j])]:
            out[str((702 if old else 706) + j)] = panel(root, old, j, source)
    return out


if __name__ == "__main__":
    from experiments.cale import full

    full.atomic(
        p.ROOT / "pivot-neighbor-outside.json",
        json.dumps(run(p.ROOT), indent=2, sort_keys=True) + "\n",
    )
