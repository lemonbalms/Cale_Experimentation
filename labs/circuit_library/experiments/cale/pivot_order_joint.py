"""Post hoc. Track the same pair through four settings and audit layout drift."""

import json

from experiments.cale import pivot_permute_report as r
from experiments.cale.causal_stats import check

p = r.p


def winner(record, arm, role, t):
    k = 4 * p.I[arm] + 2 * role + t
    a, b = record["values"][k]
    check(a >= b, "invalid top scores")
    return record["top"][k][0] if a > b else -1


def case(pair, row, role, t, key):
    current = ord(pair[role][t * 3]) - 33
    donor = pair[1 - role]

    def pick(arm):
        return winner(row, arm, role, t)

    alt = p.change(donor, key)
    expected = ord(donor[-1]) - 33, ord(alt[-1]) - 33
    ok = pick("clean") == current
    answers = []
    for name, goal in zip(("original.last", "changed.last"), expected, strict=True):
        v = pick(name + ".swap")
        answers.append(v)
        ok &= v == goal and all(
            pick(name + "." + s) == current for s in ("move", "rotate")
        )
    return answers, bool(ok)


def main(root=p.ROOT):
    rows, dig, _ = r.read(root)
    ref = p.preflight.read(root / "pivot-permute.json")
    check(ref["hashes"] == dig, "score digest")
    result = {}
    for g, group in enumerate(p.GROUPS):
        natural = ref["cohorts"][group]["paired"]
        panel = {}
        for role in range(2):
            for t in range(2):
                sets = []
                same_source = []
                for j, key in enumerate(p.ORDERS):
                    matched = []
                    original = []
                    for i, pair in enumerate(p.panels()[g]):
                        row = rows[192 * g + 96 * j + i]["scores"]
                        check(
                            row["top"][64 + 2 * role + t][0]
                            == ord(pair[role][3 * t]) - 33
                            and row["values"][64 + 2 * role + t][0]
                            > row["values"][64 + 2 * role + t][1],
                            "natural answer",
                        )
                        answers, ok = case(pair, row, role, t, key)
                        original.append(answers[0])
                        if ok:
                            matched.append(i)
                    check(
                        natural[key][role][t]["last"] == matched,
                        "different matched set",
                    )
                    sets.append(set(matched))
                    same_source.append(original)
                panel[f"{role}.{t}"] = {
                    "same_source_changed": [
                        i + 1
                        for i, (a, b) in enumerate(zip(*same_source, strict=True))
                        if a != b
                    ],
                    "ends": len(sets[0]),
                    "middle": len(sets[1]),
                    "both": [i + 1 for i in sorted(sets[0] & sets[1])],
                }
        result[group] = panel
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
