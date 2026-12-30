"""Test batch-dependent changes on every strict error found by the native screen."""

from experiments.cale import lab_plan
from experiments.cale import pivot_rescue as prior
from experiments.cale.causal_stats import check

ROOT = prior.ROOT
PLAN = {
    "parent": lab_plan.digest(prior.PLAN),
    "status": "Exploratory paired replay of all 62 strictly wrong A answers. Chosen after the initial instability, not new evidence of general error rates.",
    "arms": ["screen", "move", "company", "repair"],
    "controls": "Replay the same 64 prompts in the original order. Move the target to a different row by circular shift of the whole batch without changing membership. Rotate its challenge quartet batch to keep the exact original row while changing only the other inputs. Check against both recorded winners. Never score a changed question.",
    "repair": "Run the changed-company batch again. Only if the target expert input, top-eight indices and mixing weights exactly match the original on all tokens and the expert output differs, substitute the original output on that one row at that layer. No downstream state or vocabulary scores copied. No model writes. Record when the substitution was or was not possible.",
    "audit": "Per layer compare incoming residual, before and after attention, expert inputs, indices, routing weights, grouped expert output, MLP output and outgoing residual. Preserve the first mismatch of every field with its location, magnitude and counts. Check all 64 original scores after rolling. Repeated companion rows are not independent samples.",
}


def assignments(summary):
    panels = prior.groups("challenge", summary)
    byword = {
        word: (j, n)
        for j, batch in enumerate(prior.screen.batches())
        for n, word in enumerate(batch)
    }
    quests = [w for group in panels for quartet in group for w in quartet]
    out = []
    for ci, label in enumerate("AB"):
        for i, r in enumerate(summary["cohorts"][label]["cases"]):
            if r["lead"] >= 0 or r["tie"]:
                continue
            k, n = byword[r["word"]]
            idx = 4 * (ci * 96 + i)
            check(quests[idx] == r["word"], "assignment")
            out.append((label, i, k, n, idx // 64, idx % 64))
    check(len(out) == 62 and len(set(out)) == 62, "all errors")
    return out, quests


def trials(summary, job):
    targets, quests = assignments(summary)
    bat = prior.screen.batches()
    records = []
    for label, i, k, n, j, m in targets[job::3]:
        base = bat[k]
        compare = quests[64 * j : 64 * j + 64]
        off = (m - n) % 64
        same = base[-17:] + base[:-17]
        other = compare[off:] + compare[:off]
        check(
            base[n] == same[(n + 17) % 64] == other[n] and len(set(other)) == 64,
            "row alignment",
        )
        meta = {
            "cohort": label,
            "case": i,
            "word": base[n],
            "source_batch": k,
            "slot": n,
            "challenge_batch": j,
            "challenge_slot": m,
        }
        records.append((meta, [base, same, other, other]))
    return records
