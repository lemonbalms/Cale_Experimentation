"""Separate donor information written on the list from information on the choices."""

from experiments.cale import causal_beforeadd as prior
from experiments.cale import lab_plan
from experiments.cale import paired_phrases as prompts
from experiments.cale.causal_stats import check

NAME = "regions-117"
SEED = 280170
FRAMES = prior.FRAMES
BATCH = prior.BATCH
ROT = ("rot1", "rot2")
FORWARD = ("all", "list", "options")
BACK = ("undo_list", "undo_options")
EDITS = FORWARD + BACK
ARMS = ("base", "noop", "replay", "rebuild") + tuple(
    k + s for k in EDITS for s in ("", "_rot1", "_rot2")
)
SITES = prior.SITES
FINGERPRINTS = {
    280170: (
        "887aa3cc9ad0647ccb474bccbda13d019080593c160cdb7927c58fc8532521b3",
        "6f8f6645b209d55a8f279fca6e88ee1af6062fe55fef3febfb63fe8af09b9321",
    ),
    280172: (
        "eec40f473b0f48b5141c607e933ea35a38caf57055af78fbcefe668b3053f872",
        "a15088374a3910bfc94bbcbbf2b550096a3308337b589b46f2a6741a7e3b0461",
    ),
    280178: (
        "b104c2d3e8c1b54a3213977cd1446bca08bbd85159fcc7cddb4124c040add2e8",
        "828dab1e64ee023a43aca69f9d4f6411b7d956c8ba3851865c55ea78cb1df407",
    ),
    280180: (
        "864de53fda67810b43073edee80b887c9938f66c7715b974bc3e40af955b6c4e",
        "4a695f404529764317bb092a664df6bb6e9d80ba95d2923c832bef6e28a3e369",
    ),
}
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "design": "Locked before inference on 280170 and independent 280172. Same two phrasings as 115-116. No filtering, retraining or head edits. After L19 exchange the list [-56:-37], choices [-37:-13] or both between suffix partners. From both restore list, restore choices, or restore both. Two rotations matched to each realized displacement at its actual starting state. Require no-op, double swap, two-part restoration and complementary single-site identities at L19-39 and four scores.",
    "endpoints": "In each frame require positive native 부터 minus 에서 for physical last minus first logit and signed winner (+1 last, -1 first, 0 other or tie). For each ending and particle require movement of each forward arm relative to base toward the other prompt (positive on 에서, negative on 부터). Undo is whole swap minus restoration, same sign rule. Test raw and minus absolute per-list effect of each direction control at its own start.",
    "interaction": "Test both signs of all - list - options + base in the same orientation. Require excess over absolute paired interaction controls formed both as undo_list minus forward list and undo_options minus forward options for each rotation. The unrotated differences must agree. No additivity claim on failure.",
    "decision": "2 frames x 2 endpoints x 7 conjunctions. 100000 common paired draws resampling lists within 24+24 panels, RNG 291953. Means in each panel and lower quantile 0.025/30 must be positive at ten decimals on all cells and both fresh studies. Strict forward transfer needs both endpoints plus at least one common list per panel across both endings with native first/last switched both ways, both rotation pairs unchanged. Strict restoration needs same-list strict whole exchange, restoration of both original answers and both undo controls retaining exchanged answers. Interpret partial results only after strict whole transfer in same frame. Carry only strictly replicated single-site transfers to L23. If neither, investigate intermediate communication. Report every failure and native opportunity count.",
}


def rows():
    return prompts.make(SEED, FRAMES)


def contract_for(data, rules):
    text, ids = FINGERPRINTS[rules["seed"]]
    check(lab_plan.digest([prompts.render(r) for r in data]) == text, "prompt drift")
    return rules | {"rows": lab_plan.digest(data), "input_ids": ids, "sites": SITES}


def contract():
    return contract_for(rows(), RULES)
