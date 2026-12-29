"""Natural particle minimal pairs for a fixed truth, rank and sentence length."""

from experiments.cale import causal_compass as screen
from experiments.cale import causal_conduit as design
from experiments.cale import preflight
from experiments.cale.causal_stats import check

NAME = "suffix-83"
SEED = 280131
weight = screen.weight
project = screen.project
ARMS = ("base", "noop")
BATCH = 16
FORMS = ("original", "edge")
SUFFIXES = ("에서", "부터")
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "heads": weight.LOCK,
    "arms": list(ARMS),
    "suffixes": list(SUFFIXES),
    "design": "48 fresh lists, 24 permutations twice, endings find/choose, with and without 끝, both sides and both ranks, no answer filtering. Change only 에서 to 부터 at token 26 without 끝 or 27 with 끝. Gold remains fixed, compare gold vs opposite endpoint. Score A-D strict top, ties fail. Duplicate no-op. Do not compare across lengths as a single-word intervention.",
    "primary": "Without 끝 predict a larger true-minus-opposite gain for right than left. Require right gain, right strict accuracy gain and right minus left gain in both margin and accuracy, separately for both ranks and endings. Also require gain in two-rank simultaneous correct on right for each ending. Test with 끝 separately under identical rules. 10000 pair-preserving bootstrap resamples within 24-list panels, 97.5% intervals over two contexts, positive lower limits and both panel means. Report all side cells, transitions and strict four-question patterns even on failure.",
    "next": "Test L19 and L23 on independent prompts for the no-끝 condition regardless of outcome. Restrict claims to supported ranks/endings, no claim of full directional improvement if any prerequisite misses. Predefine paired individual-list and cross-ending controls for later transfers.",
}


def fresh(seed, name, forms=FORMS):
    data = screen.fresh(seed, name, forms)
    rows = []
    for i in range(0, len(data), 4):
        group = data[i : i + 4]
        for j, new in enumerate(SUFFIXES):
            for r in group:
                old = SUFFIXES[int(r["form"] == "edge")]
                text = r["question"]
                check(text.count(old + " ") == 1, "ambiguous particle")
                rows.append(
                    r
                    | {
                        "id": r["id"] + f"-s{j}",
                        "suffix": j,
                        "question": text.replace(old + " ", new + " "),
                    }
                )
    return rows


def rows():
    return fresh(SEED, "particlecheck")


def contract():
    return design.seal(rows(), RULES)
