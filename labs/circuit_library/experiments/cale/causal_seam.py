"""Where does the context enter the fixed choice direction?"""

from experiments.cale import causal_phrase as phrase
from experiments.cale import lab_plan, preflight

NAME = "seam-52"
SEED = 280094
weight = phrase.weight
project = phrase.project
CELLS = ("natural", "omit", "split", "suffix")
SITES = ("space", "edge", "window")
EDITS = ("send", "control", "hold", "via", "restore")
ARMS = ("base", "noop", "tail", *(s + "_" + e for s in SITES for e in EDITS))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "arms": list(ARMS),
    "design": "48 fresh lists. Within each side and rank pair B with omitted prefix, and direction split with particle split. All four printed options identical. Primary right first: require identical absolute positions and token IDs from the space immediately after the particle to end within each pair. Left descriptive (one-token offset for omission). Same UTF-8 for synthetic pair.",
    "upstream": "Swap complete post-L19 residual streams from same list and rank. Space after particle, last space before first displayed number, and inclusive 31-token shared window from first space to second. Also report first option digit through final input (tail) separately. Compare each of first three with same-site, same-norm cyclically rotated delta (257 flattened channels, <3% error). Score target minus mirror, reverse sign on stronger recipient. No label in intervention.",
    "path": "For each upstream swap, at L21 preprojection of H30/31 at four option-final digits isolate induced change along fixed English axis. Via sends that component alone on clean background. Hold removes it from the swap. Restore combines complement and component, require exact swap scores. Noop equals base.",
    "tests": "Primary site is window. Require improved baseline margin and strict paired right accuracy. In each transfer direction require positive send and send minus abs(control) to localize. Additionally require positive via and send minus hold to support partial mediation. Test natural and synthetic separately; to generalize require both. For positive require paired 95% lower and both panel means >0 (10000 draws as recenter-45). Single sites secondary, require window gain over each singleton to claim broader contextual advantage. Count strict simultaneous mirror-to-target and target-to-mirror switches on same lists without conditioning. Rank 2 and left separately.",
}


def rows():
    result = phrase.previous.rows(SEED)
    for i, r in enumerate(result):
        j = i % 8 // 2
        r.update(id=f"seam-{i}", style=CELLS[j])
        if j < 2:
            del r["pieces"]
            if j == 1:
                r["question"] = r["question"].replace("목록의 ", "")
        elif j == 2:
            r["pieces"] = phrase.previous.pieces(r["left"], "split")
    return result


def contract():
    data = rows()
    return RULES | {
        "rows": lab_plan.digest([data, [project.fit.factor.render(r) for r in data]])
    }
