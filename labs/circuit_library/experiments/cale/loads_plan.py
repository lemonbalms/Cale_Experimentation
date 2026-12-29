"""Independent check of count-only mediation. No reuse of the calibration lists."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cale import lab_plan, preflight, spacing_inputs
from experiments.cale import single_plan as prev
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"217": (280387, 280389), "218": (280392, 280393)}
SEEDS = {
    s: f"loads-{g}{suffix}"
    for g, seeds in COHORTS.items()
    for s, suffix in zip(seeds, "ab", strict=True)
}
MODES = ("native", "zero", "all", "back", "alone")
RULES = {
    "revision": preflight.REVISION,
    "time": "Set after observing the 214 arithmetic interventions. Reject new-list exactness on even one failure. Do not pool two distinct tests to rescue either.",
    "selection": "First four 48-list seeds after 280383 without overlap in sorted number sets across all 9360 prior lists. No score screening. Same Korean list task with first and last cues balanced within 24-list strata.",
    "217": "Independent 95-token replication. Standard (0) and simultaneously fused (3) BD targets requesting the second number D. Seven peer sentences with the same list and question vary in cut only. A is standard, B double-fused. All ties and errors retained.",
    "218": "Extension to the original 94-token template. Target row is an ascending first pair asking for the first option, cycling equally over the six letter pairs. The other seven rows change which number is requested and option layout by asking the opposite first/last question. Same target IDs and batch size. No imposed token cuts. No prediction of a minimum number of winner changes.",
    "arms": list(MODES),
    "interventions": "In both directions swap the full target routed output at layer 0 alone with live downstream peers (zero). Independently, at every layer use only the opposite seven peers’ expert counts as sorted zero padding (all), then in a separate full pass restore own counts after the opposite calculation (back). In alone, isolate only the target's routed expert calls. Other operations stay batched. Inspect all layer outputs, not only final hidden states.",
    "primary": "Require different native logits in at least 90/96 per condition. Require all and back to reproduce the opposite and own targets respectively at all 40 layers and all four logits in 96/96 lists in both directions. Require alone to give identical target states and scores in both contexts. Require zero to match the donor state at layer 0. Test zero alone for exact recovery separately, not a prerequisite for count mediation.",
    "auxiliary": "For each condition report margins and unique accuracy, all tie-inclusive top-set changes and exact scores. No minimum accuracy in intentionally perturbed inputs. Require stable 217 standard and 218 native tasks >=72 unique wins per 96 per context for any claim about intact behavior. Test D loss in 217 alone and both live contexts with four positive panel means and a positive 0.025/2048 quantile over the previous stratified 100000 resamples, on both margin and sole wins. No monotonic interpretation of flipped choices.",
}


def history():
    q = prev.first.old.prior.previous
    return q.f.history(
        (
            *q.prior.SEEDS,
            *q.SEEDS,
            *prev.first.old.prior.SEEDS,
            *prev.first.old.SEEDS,
            *prev.first.SEEDS,
            *prev.SEEDS,
            *SEEDS,
        )
    )


def forms(seed):
    check(seed in SEEDS, "unknown seed")
    return ("0", "3") if seed in COHORTS["217"] else ("orig",)


def generate(seed):
    mode = forms(seed)
    source = prev.first.old.prior.layout_rows(seed)
    rows = []
    for k in range(48):
        cue = (k // 6) % 2
        for side in range(2):
            orig = mode == ("orig",)
            pairs = (
                ("AB", "AC", "AD", "BC", "BD", "CD")
                if orig
                else ("BD", "AD", "CD", "BC")
            )
            for j in range(4):
                pair = pairs[(k + j) % 6] if orig else pairs[j]
                tail = "".join(c for c in "ABCD" if c not in pair)
                if (k // 3) % 2:
                    tail = tail[::-1]
                for flip in (0, 1):
                    row = spacing_inputs.frame(
                        source,
                        k,
                        k,
                        cue ^ side if orig else cue,
                        0 if orig else 1,
                        pair + tail,
                        flip,
                        -1 if orig else side * 3,
                        f"loads-{seed}-{k}-{side}-{j}-{flip}",
                    )
                    rows.append(row)
    check(len({r["id"] for r in rows}) == len(rows) == 768, "matrix")
    for k in range(48):
        left, right = rows[16 * k : 16 * k + 8], rows[16 * k + 8 : 16 * k + 16]
        for a, b in zip(left, right, strict=True):
            check(a["letters"] == b["letters"] and a["list"] == b["list"], "matched")
            check((a["question"] == b["question"]) == (mode != ("orig",)), "cue")
            for r in (a, b):
                check(
                    r["options"][r["slot"]] == r["list"][-1 if r["cue"] else 0],
                    "answer",
                )
    return rows


def layouts(seed, block, x):
    check(x in forms(seed) and block in range(48), "layout")
    first = 16 * block
    target = first + 8 * int(x == "3")
    return [
        [target, *range(first + side * 8 + 1, first + side * 8 + 8)] for side in (0, 1)
    ]


def contract(seed, rows, info):
    return {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "inputs": info,
        "task": lab_plan.digest(RULES),
        "batches": lab_plan.digest(
            [layouts(seed, k, x) for k in range(48) for x in forms(seed)]
        ),
    }


def tokens(seed, tok):
    rows = generate(seed)
    ids, info = spacing_inputs.encode(rows, tok)
    for k in range(48):
        for x in forms(seed):
            a, b = layouts(seed, k, x)
            check(
                ids[a[0]] == ids[b[0]]
                and all(ids[i] != ids[j] for i, j in zip(a[1:], b[1:], strict=True)),
                "matched target",
            )
            check(
                all(
                    (tok.decode(ids[i]) == tok.decode(ids[j])) == (x != "orig")
                    for i, j in zip(a[1:], b[1:], strict=True)
                ),
                "peer content",
            )
    return ids, contract(seed, rows, info)


def inputs():
    data = preflight.read(ROOT / "loads-inputs.json")
    check(
        lab_plan.digest(data)
        == "ee195c5ecf6b76d5fb8e0b668141ab14d79938eea23afb1c086f828473282a9a",
        "unsigned inputs",
    )
    return data


if __name__ == "__main__":
    check(len(history()) == 9552, "overlap")
    with redirect_stdout(sys.stderr):
        tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps({s: tokens(s, tok)[1] for s in SEEDS}, indent=2))
