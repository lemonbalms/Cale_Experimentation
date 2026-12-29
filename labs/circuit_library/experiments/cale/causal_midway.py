"""Check which changes reach the choices after two more layers, from both origins."""

from experiments.cale import causal_regions as prior
from experiments.cale import paired_phrases as prompts

NAME = "midway-119"
SEED = 280178
FRAMES = prior.FRAMES
BATCH = prior.BATCH
ROT = prior.ROT
FORWARD = ("all", "via", "via_list", "via_options")
BACK = ("cut",)
CONDITIONAL = ("drop_list", "drop_options")
EDITS = FORWARD + BACK + CONDITIONAL
START = {k: "base" for k in FORWARD} | {
    "cut": "all",
    "drop_list": "via",
    "drop_options": "via",
}
FIRST = (
    "base",
    "noop",
    "replay",
    "all",
    "all_rot1",
    "all_rot2",
    "src_list",
    "src_options",
)
ARMS = ("base", "noop", "replay", "rebuild", "reopen") + tuple(
    k + s for k in EDITS for s in ("", "_rot1", "_rot2")
)
SITES = prior.SITES
FINGERPRINTS = prior.FINGERPRINTS
RULES = {
    "seed": SEED,
    "model": prior.RULES["model"],
    "frames": list(FRAMES),
    "batch": BATCH,
    "arms": list(ARMS),
    "early": list(FIRST),
    "design": "After the strict L19 whole-only result on 117/118. Freeze two unseen panels of 48 lists, seeds 280178 and 280180. Separate original and previously selected wording. After L19 exchange list and options (all), or one region (src_list, src_options). At L21 only, send the 24 option states from each into the base (via, via_list, via_options). In all restore base choices (cut) then reopen. In via use choices from src_options or src_list instead (drop_list, drop_options). No L23 edit, no item selection.",
    "control": "Paired positions at layers indexed from zero. Exact unchanged upstream state before altered token range, double swap, no-op, undo via to base, reopen cut to all. Dropping either source at L21 must equal sending the other alone. Check exact layer states and scores. Two matched rotations for each of seven edits, from each actual origin, checked per token after BF16 rounding.",
    "statistics": "28 conjunctions, two phrasings, seven changes, logit last minus first and signed choice (last +1, first -1, else 0). Positive native 부터 minus 에서 and positive signed effects on both particles and endings. 에서 edited minus base, 부터 reverse. For cut measure loss relative to all, for drop_* relative to via, with same sign rule. Require each raw effect and each minus absolute paired rotation to pass in both panels and lower quantile 0.025/30 positive after rounding to 10 decimals, same 100000 paired 24+24 bootstrap, seed 291953. Require independent replication.",
    "decision": "Whole transfer must pass before interpretation. As 117, require both endpoints and common bidirectional first/last swaps with both rotations unchanged on both endings in each panel. Cut additionally requires restoration of both answers on strict whole items and both cut controls retaining swapped answers. Claim a complete behavioral route only for same-list whole, via and cut intersection with all three endpoint gates, in both panels per study. Require via and both corresponding drop endpoints before attributing a conditional contribution to that source. A drop comparison alone is not behavioral mediation. Measure separately the norm of the list-induced change in the choices with the initial choice state fixed. No isolated 19-to-23 tracing or weight claim.",
}
contract_for = prior.contract_for


def rows():
    return prompts.make(SEED, FRAMES)


def contract():
    return contract_for(rows(), RULES)
