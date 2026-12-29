"""Lock side-specific effects before either independent sample is opened."""

from experiments.cale import flank_inputs as f
from experiments.cale import flank_repeat as pilot
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT, SEEDS, COHORTS = f.ROOT, f.SEEDS, f.COHORTS
WIDTH, LAYERS, MASKS, SITES = 13, (19, 23), f.MASKS, f.prior.SITES
sites = f.prior.sites
ARMS = tuple(
    f"{d}.{s}.{a}"
    for d in MASKS
    for s in (*SITES, "other")
    for a in (("live",) if s == "other" else ("live", "n0", "n1", "lock"))
)
FORM = "edge"
SELECTION = "5e00dd19b4ac5b92f73e760182c7686cc0712acaca138803b2875c656621ea01"
INPUTS = {seed: pilot.TOKENS[seed][pilot.FORMS.index(FORM)] for seed in SEEDS}
SIGNED = {
    280306: "3105a19e0c91853e8611d2a94aac25ba4f2228dd096d55bc71f6cf28e76c92ae",
    280307: "86a41cfd9874d860c0551bbe67945e4281dee9430a1d2d0973facc3d79927334",
    280308: "974c0c922e69e8fb8d48757fec53145ca9fbdb07cf6642efff041c750675609f",
    280312: "e6eb760ba603f2381232a7d73528f51043fdc6cc349079930f83fd674e40c0ec",
}
RULES = {
    "selection": SELECTION,
    "form": FORM,
    "design": pilot.RULES,
    "native_pairs": f.PAIRS,
    "gates": "Both groups pass original native criteria on 32 separate cells without pooling. No intervention until then.",
    "layers": list(LAYERS),
    "arms": list(ARMS),
    "masks": MASKS,
    "design_bits": "Per 48-list seed: g=0 candidates before distractors, g=1 candidates after. Mask bits 1 c=candidate letters inverted, 2 b=candidate digits reversed, 4 r=other letters inverted on receiver, 8 q=question cue. Source mask XOR3 when d=r and XOR7 when d!=r. c=0,r=0 means receiver ABCD and c=1,d=0 means donor ABCD. Both cannot be ABCD. Always track endpoints separately from actual truth.",
    "outcome": "For target minus rival score and choice, M(c,r,d) after joint transplant. Use same-list pairs holding g,b,q fixed. Also use M minus native on each row. Model outputs are the four next-letter scores, not generation.",
    "primary": "At 19, predict recipient effect M(0,1,d)-M(0,0,d)>0 at both d, source effect M(1,r,0)-M(1,r,1)>0 at both r ONLY g=1. At 23 predict both reverse sign. Test each side separately. If both effects reflect only local letters, predict persistence of M(1,1,1)-M(0,1,1)>0 at 19 and <0 at 23, where neither side is ABCD. Benchmark M(1,0,0)-M(0,0,0) in same directions. Also test decrease (19 minus 23); do not infer sign reversal from decrease alone.",
    "controls": "Require both raw and native-adjusted, separately >0 and above absolute corresponding contrasts on native-adjusted n0 and n1 joint transfers, plus native-adjusted other sites (a stringent comparison including genuine changes there). Always require positive four panel means and lower bounds, all distinct cells, both groups, score and choice, live and fixed. Prefix-lock and lock_fixed sensitivity retain live directional and other controls. Report counts of surviving tests, no post hoc exclusions.",
    "null": "g=0 donor tag, digit and both source states should match exactly across d. Check max absolute and relative L2 distance before splice and exact 4-logit equality for all paired transfers. g=1 donor can differ. Test practical equivalence separately for receiver and donor on raw and native-adjusted mean contrasts, requiring paired bounds on both signs inside 0.5 logit and 0.05 choice units on every cell, not just failure to detect. Never equate a null output effect with absent encoding.",
    "joint": "For both donors and each layer, predict native O dominates singles T,D and joint J dominates T,D at 19. Test O+J-T-D>0, and decrease at 23, against absolute n0,n1 interaction contrasts. Singles must exceed abs(O-other) as well. For choice recovery require all five and >=90% retention among native tracked in every cell for strong invariance. Count joint recovery among both single flips separately. Never infer pathway from conditional counts.",
    "counterfactual": "Keep per-row forecasts, native choice and truth. Predict rival for tag and for digits at 19, tag and joint at 23. Other retains. Simpler alternative joint always follows tag.",
    "verification": "Full true native replay per cut, same 8 examples. Confirm norm-matched within 1e-9 relative per token and component removal and replacement at splice. Identical input on restoration does not constitute an independent downstream path rescue. All records retained.",
    "statistics": f.RULES["statistics"]
    + " For side effects all unique contrasts retained: 16 receiver, 8 source, 8 per local-order comparison. The four confidence panels are defined by contiguous groups of 24 lists. Equivalence uses both one-sided tests on paired margins.",
}


def generate(seed):
    return pilot.generate(seed, FORM)


def batch_inputs(seed, tok):
    return pilot.encode(seed, FORM, tok)


def source_gap(z, location):
    """Compare the two possible source states for every receiver, before editing."""
    import torch

    idx = torch.arange(8, device=z.device)
    result = {}
    for name in SITES:
        a = z[:, location[name]].double().flatten(1)
        u = a[idx ^ 3]
        delta = u - a[idx ^ 7]
        v = torch.linalg.vector_norm(delta, dim=1) / torch.linalg.vector_norm(
            u, dim=1
        ).clamp_min(1e-30)
        result[name] = torch.stack([delta.abs().amax(1), v], 1).tolist()
    return result


def predictions(rows):
    return pilot.targets(rows) | {
        "pattern": {
            f"{cut}.{u}": {
                "joint_model": "rival"
                if (u == "tag" or (cut, u) in [(19, "digits"), (23, "both")])
                else "target",
                "simple": "rival"
                if (u in ("tag", "both") or (cut, u) == (19, "digits"))
                else "target",
            }
            for cut in LAYERS
            for u in (*SITES, "other")
        }
    }


def contract(seed):
    rows = generate(seed)
    return RULES | {
        "seed": seed,
        "tokens": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "sites": lab_plan.digest([sites(r) for r in rows]),
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    rules = preflight.read(folder / "rules.json")
    seed = rules["seed"]
    check(
        folder.name == SEEDS[seed]
        and rules == contract(seed)
        and lab_plan.digest(rules) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == rules["predictions"],
        "signature",
    )
    return seed


def check_selection():
    result = pilot.choose()
    check(
        result == preflight.read(ROOT / "flank-repeat.json")
        and lab_plan.digest(result) == SELECTION
        and result["selected"] == FORM,
        "changed screening",
    )
    return len(f.history())


if __name__ == "__main__":
    print("lists", check_selection())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        obj = contract(seed)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
        print(seed, lab_plan.digest(obj))
