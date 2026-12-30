"""Secondary test fixed during the forward pass, before layer 39 scores were available."""

import json

import numpy as np

from experiments.cale import lab_plan, trio_stats
from experiments.cale import pivot_atlas_report as r
from experiments.cale.causal_stats import check

p = r.p
PLAN = {
    "input": lab_plan.digest(p.PLAN),
    "status": "Secondary prediction fixed after starting the GPU workers, before reading any layer 39 outcomes. Preserve primary decisions independently.",
    "unit": "For each ordered pair of rivals c and d in the same four-letter set, average the two trials in which the true letter is neither c nor d and c is requested. One value per stem.",
    "transfer": "Require c minus d to increase on injection compared to clean, matched control and sign reversal. Require the sign reversal to decrease c minus d versus clean. Test all four contrasts in both cohorts. Require all three rival pairs and the parent group eligibility for a letter. Preserve each failed contrast.",
    "budget": "24 ordered pairs x 4 contrasts x 2 cohorts plus 56 primary contrasts = 248, within the original family of 512. No new independent prompts. Require all four block means and both lower bounds positive using the original settings.",
}


def effects(words, ids, records, source, rival):
    out = []
    a, b = [ord(k) - 65 for k in (source, rival)]
    for quartet, key in zip(words, ids, strict=True):
        ends = [w[-1] for w in quartet]
        pairs = []
        for j, c in enumerate(ends):
            if c in (source, rival):
                continue
            rotation = (ends.index(source) - j) % 4
            record = records[key, rotation]
            check(
                record["item"] == key and record["shift"] == rotation,
                "mismatched rotation",
            )
            z = record["readout"]["letters"]
            clean, code, control, reverse = [
                z[4 * r.I[k] + j][a] - z[4 * r.I[k] + j][b]
                for k in ("clean", "code", "code.control", "reverse")
            ]
            pairs.append(
                [code - clean, code - control, code - reverse, clean - reverse]
            )
        check(len(pairs) == 2, "eligible recipients")
        out.append(np.mean(pairs, axis=0))
    return np.asarray(out)


def main(root=p.ROOT):
    _, hashes, code, _, _, records = r.load(root)
    panels = p.panels()
    summary = {}
    for j, label in enumerate("AB"):
        terms = {}
        qualified = {}
        for g, family in enumerate(p.FAMILIES):
            first = 96 + j * 192 + g
            ids = range(first, first + 192, 2)
            words = panels[1 + j][g::2]
            primary = r.by_group(words, records, ids, code["length"])
            qualified[family] = primary["qualified"]
            for a in family:
                for b in family:
                    if a == b:
                        continue
                    data = effects(words, ids, records, a, b)
                    for i, k in enumerate(("raw", "control", "opposite", "negative")):
                        terms[a + b + "." + k + ".margin"] = (data[:, i], 0)
        check(len(terms) == 96 and len(terms) * 2 + 56 <= 512, "family")
        tests = trio_stats.evaluate(terms, family=512)
        pairs = {
            a + b: qualified[family]
            and all(v["pass"] for k, v in tests.items() if k.startswith(a + b + "."))
            for family in p.FAMILIES
            for a in family
            for b in family
            if a != b
        }
        summary[label] = {"qualified": qualified, "tests": tests, "pairs": pairs}
    passed = {
        k: all(g["pairs"][k] for g in summary.values()) for k in summary["A"]["pairs"]
    }
    letters = {a: all(ok for k, ok in passed.items() if k[0] == a) for a in p.LETTERS}
    return {
        "plan": lab_plan.digest(PLAN),
        "hashes": hashes,
        "cohorts": summary,
        "pairs": passed,
        "letters": letters,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
