"""Disentangle attention and expert writes at the final input position."""

from pathlib import Path

from experiments.cale import binding_plan as prev
from experiments.cale import preflight
from experiments.cale.causal_stats import check

SEEDS = {280208: "injection-141", 280209: "reinjection-142"}
BATCH = 8
SITES_TO_TEST = (31, 36, 38)
TERMS = ("incoming", "attention", "combined", "expert", "output")
EXTRA = ("pass38", "block38", "same38", "display38")
CONDS = ("", "_null0", "_null1")
EDITS = tuple(k + str(i) for i in SITES_TO_TEST for k in TERMS) + EXTRA
IDENTITY = {
    "replay": "base",
    "restore31": "base",
    "restore36": "base",
    "restore38": "base",
    "open38": "attention31",
}
ARMS = ("base", *IDENTITY, *(k + c for k in EDITS for c in CONDS))


def generate(seed):
    rows = [r for r in prev.generate(seed) if not r["mask"] & 10]
    check(len(rows) == 384 and len({r["id"] for r in rows}) == 384, "coverage")
    for i, r in enumerate(rows):
        check(
            (r["block"], r["ending"], r["mask"])
            == (i // 8, i // 4 % 2, (i // 2 % 2) * 4 + i % 2)
            and r["letters"] == "ABCD",
            "order",
        )
        for j in (1, 2, 3):
            a, b = map(prev.axes, (r, rows[i ^ j]))
            check((a["label"] == b["label"]) == (j == 3), "donor")
    return rows


def fingerprint(packed):
    tok = preflight.check_tokenizer(Path(packed))
    for seed in SEEDS:
        print(seed, prev.g.prompts.fingerprint(generate(seed), tok))


RULES = {
    "seeds": list(SEEDS),
    "revision": preflight.REVISION,
    "order": list(ARMS),
    "arms": list(EDITS),
    "restore": IDENTITY,
    "selection": "Based only on earlier 139+140 native trajectory. Test L31 (jump), L36 (first eligible read), L38 (sustained). All zero-indexed. Localize only among these sites; no earliest global claim.",
    "inputs": "48 new lists per trial, two endings, ABCD only. Each ending crosses particle and physical endpoint-number swap. Expected model choices: first for 에서, last for 부터. Actual correct choice always last. Never filter. Same endpoints, distinct requested letters under display swap. Pair xor1 for suffix, 2 for display, 3 for simultaneous flip keeping predicted label.",
    "intervention": "At final prompt token let R be the attention residual, A the realized gated attention update, X=R+A, M the realized gated expert write and H=X+M. Carry over partner R only (incoming), A only (attention) or X (combined), then run receiver MLP. Also M alone at fixed X (expert), or H (output). All alterations within the same ending. Unedited prefix exactly preserved. Swap back and replay native. Both directions of suffix exchange are tested.",
    "channel": "At L38 A only, also exchange donor by display (display38) and by both display and particle (same38). Pass38 transplants only the L38 A produced after the L31 A-only edit back into native R. Block38 holds L38 A at native in that edit, then open38 puts the changed A back exactly. Each edit gets two independently seeded background-preserving signed permutations at the actual X or H, norm error <=1e-9. No readout edits. For block38 compare to attention31. Originals, reinsertions, intermediate restoration, score replay and unaffected prefixes must match exactly.",
    "control_seeds": prev.RULES["control_seeds"],
    "eligibility": "Both cohorts, all 8 cells and panels have positive tracked-minus-rival score and winner contrasts and adjusted lower bounds above zero. >=36/48 expected choices per cell; >=32 both choices tracked per cell and each partner. Ties excluded from success. Truth reported separately. No selection based on successes.",
    "effects": "Score and unique winner contrasts: expected label minus its opposite endpoint, others and ties 0 for winner. Difference start minus edit, except block38 edit minus attention31. For A vs each of the other four components per layer compare signed effects minus absolute paired control difference. Raw and after subtracting each absolute control all positive in both panels with stratified paired bootstrap lower>0. 100k resamples, PCG64 291953, 24 + 24, .025/256 per tail; conjunction over cells and trials.",
    "decision": "Each transfer requires both metrics and eligibility. First among three sites by component, reported separately. Selective L38 attention also requires display38 pass and same38 >=90% preserved in each initially tracked cell. Chain requires attention31, pass38, block38 and attention38 pass, plus at least 1 shared list in each panel in each trial with both original choices tracked, each transfer switching to predicted opposite, each null staying with start, block recovering native and open returning to attention31 for all 8 cells. Report failures and individual effects independently. No claim that components are equal in size.",
}
FINGERPRINTS = {
    280208: (
        "d13bb6bf42fde05d33ad0054bcf1feaaa3777f71facaccfec8b3acd6656ff74c",
        "ab46949f5c2913594043ba89d6a26335605d8f58401571e85ec806356c78c67e",
    ),
    280209: (
        "3d411cefc4f542a6c154bb1eaf9e878838ec6380b1c4d7035ad8cf7dbe270136",
        "48ab13263e23ef8db32412deb65bbf2631747536104161d21e0443cc851b6d77",
    ),
}
SITES = "71794f4bd417165a107d437931cb67be0cab6f06e4c475efec8f653bb9d2e196"


def contract(seed):
    from experiments.cale import lab_plan

    rows = generate(seed)
    txt, ids = FINGERPRINTS[seed]
    check(lab_plan.digest([prev.g.prompts.render(r) for r in rows]) == txt, "prompts")
    return RULES | {
        "seed": seed,
        "rows": lab_plan.digest(rows),
        "prompts": txt,
        "ids": ids,
        "sites": SITES,
    }


def history():
    from experiments.cale.region_audit import include

    seen = prev.history()
    for seed in SEEDS:
        include(seen, generate(seed))
    check(len(seen) == 5280, "overlap")
    return seen
