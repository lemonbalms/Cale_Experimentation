"""Normal paired queries, two ways to change truth and two ways to preserve it."""

from experiments.cale import carry_plan as prior
from experiments.cale import flank_inputs as f
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

COHORTS = {"206": (280320, 280322), "207": (280324, 280331)}
SEEDS = {
    s: f"match-{g}{a}"
    for g, pair in COHORTS.items()
    for s, a in zip(pair, "ab", strict=True)
}
ROOT, WIDTH = prior.ROOT, prior.WIDTH
INPUTS = {
    280320: "959f35a3ed3ef9eeabc79d7f75334737e3f3595deb99cff97b0dc865d30e3f69",
    280322: "f92a186b95702c715bd883977dddb214c77f72ba8867f8b8a6f9fbbe6d6baa3c",
    280324: "f3523df46eda35b3c71d770fb19be61790ebcbacd8eab0d69265b21be43ab21b",
    280331: "3f59b0a77ce2fc7e0426fdc5842650152ee808538773deb81572a6ba1eda0640",
}
SIGNED = {
    280320: "d96f5224561a169336a775426b48279519ee952715d8c1eed705dec51df1c6fe",
    280322: "b37becc61ae8d26daaba7b70d9634fe19bbc074cfaaf83ebed7efe85e4a33aed",
    280324: "47e62ebb2e30f5f1f540f5bae96b53a569a9ef8b05785fb1e74d96540470e4e1",
    280331: "24c2bc3c9597209fe0a9e79c7bbd3d2a09a4e108234894c8394c29f1ac7b4601",
}
MASKS = {"letter": 1, "number": 2, "pair": 3, "outside": 4}
SITES = ("tag", "digits", "both")
MODES = tuple(f"{donor}-{site}" for donor in MASKS for site in SITES)
LAYOUTS = ("live", "fixed", "lock", "lock_fixed")
ARMS = (
    "edit",
    "edit.n0",
    "edit.n1",
    "other",
    "block",
    "block.n0",
    "block.n1",
    "near",
    "keep",
    "keep.n0",
    "keep.n1",
    "rescue",
    "revert",
)
KEYS = ["base"] + [
    bg + "." + arm + s
    for bg in ("live", "lock")
    for arm in ARMS
    for s in ("", ".fixed")
]
generate = prior.generate
batch_inputs = prior.batch_inputs
RULES = {
    "model": preflight.REVISION,
    "cohorts": {k: list(v) for k, v in COHORTS.items()},
    "task": "Same first/last Korean edge task. Original and donor are intact sentences. XOR1 swaps only printed endpoint letters, XOR2 only their displayed numbers. Both change truth to the same competing letter. XOR3 exchanges intact endpoint pairs, XOR4 flips only distractor letters. Neither changes truth. All four native comparisons within the exact 8-row batch.",
    "native": prior.RULES["native"],
    "paired": f.PAIRS,
    "masks": MASKS,
    "modes": list(MODES),
    "arms": list(ARMS),
    "keys": KEYS,
    "gate": "Both native cohorts before any interventions. Stable original/donor measured on every ordering. Retain all 32 receiver conditions in statistics including errors. Also show both-native-correct denominators and ordinary transitions separately. Earlier 8,400 lists excluded.",
    "experiment": "At layer 23 copy 2 candidate letter states, 4 candidate digits or all 6 from each natural donor. Other copies the homologous set at distractor positions. At layer 24 block restores edited sites in the transferred branch to native; keep inserts those states in the native branch with all other sites original. Near restores homologous distractor sites in the transferred branch. Rescue and revert reinsert the removed states into block and keep respectively; require exact states and exact independent final logit replays. No reuse of approximate hidden states.",
    "controls": "Both signed permutations within equal-magnitude coordinates of each receiver token, relative L2 error <=1e-9 on actual displacement, for edit at 23 and block/keep at 24 independently. Report cosines. Recompute on batch eight. Repeat with earlier positions before first transferred token reset to native every layer after splice; other locks at its own start. For each path repeat final expert evaluation with nonfinal inputs native. Require live and fixed independently and report lock and lock_fixed as sensitivity.",
    "future": "XOR4 when candidates precede other entries cannot change either candidate state set. Require exact state equality at 23 and all native logits for those transfers and their path controls except the real other transfer. XOR2 cannot change the first candidate letter state. Record exact equality.",
    "primary": "Question: can site transfer recover the donor decision and can layer 24 transmit it? Evaluate XOR1 and XOR2 separately. Predict tag for XOR1, digits for XOR2; both for each, and test opposite sites. For each changed truth, require directed margin (donor truth minus original truth) and signed choice (+1 donor, -1 original, 0 otherwise) after edit to exceed 0, original, two rotations and unrelated. Also require closer reproduction of intact donor margin and winner than original, rotations and unrelated. Compare tag vs digits in both directions. Report exact 4-logit matches, mean L1, ties and expected winner prediction. No shortcuts via magnitude alone.",
    "path": "Predict edit effect suppressed by block, reproduced by keep. For each changed truth require block closer to original than edit, both block rotations and near; keep closer to the natural donor than original, block, both keep rotations and other; keep closer to actual transferred endpoint than original, block, both keep rotations. Distances: absolute error in donor-minus-receiver margin and winner mismatch (tie is fifth value). Also require keep and block favor respective truth over rival on average. Together with 23 evidence and replay required for a route claim.",
    "specificity": "Require opposite-direction correctness for unchanged truth: after paired and outside transfers favor original over rival in both margin and choice; separately report strong retention >=90% in every cell among native-correct pairs. For selectivity require changed donor aligned edits to have greater target displacement than both unchanged on the same positions, paired on same receiver. Explicitly distinguish a path in a given edit from a task-selective mechanism. Near-zero controls and no post hoc removal. Full sentence donor truth always tracked.",
    "statistics": "One observation per list. Average all 32 masks equally; retain 32 separate means and their signs and assess front vs back separately. Require all four 24-list panel means positive and paired lower bootstrap bound >0, stratified 100000 PCG64 291953, one-sided 0.025/1024 for declared joint tests (intersection of component decisions). Report means and failed components even if negative. Require both independent cohorts and both live and final-fixed. No universal claim based on pooled results.",
    "decision": "No localization by maximum observed response. If intact-target reconstruction and block/keep fail, do not promote it from weaker tests. Localize residual/attention/experts only on replicated operation. Weight storage and domain generality remain separate questions.",
}


def positions(row, site):
    q = f.prior.sites(row)
    target = q[site]
    other = [
        i
        for i in q["other"]
        if site == "both" or (site == "tag") == ((i + 40) % 7 == 0)
    ]
    check(
        len(other) == len(target) and set(target).isdisjoint(other), "matched locations"
    )
    return {"target": target, "other": other}


def predictions(rows):
    truth = [r["prompt_gold"] for r in rows]
    expected = {}
    for name, bit in MASKS.items():
        peer = [truth[i ^ bit] for i in range(len(rows))]
        check(
            all((v != w) == (bit in (1, 2)) for v, w in zip(truth, peer, strict=True)),
            "direction",
        )
        for site in SITES:
            flip = (bit == 1 and site != "digits") or (bit == 2 and site != "tag")
            expected[name + "-" + site] = peer if flip else truth
    return {"truth": truth, "rival": [v ^ 1 for v in truth], "winner": expected}


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "positions": lab_plan.digest([[positions(r, s) for s in SITES] for r in rows]),
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    obj = preflight.read(folder / "rules.json")
    seed = obj["seed"]
    check(
        folder.name == SEEDS[seed]
        and obj == contract(seed)
        and lab_plan.digest(obj) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == obj["predictions"],
        "changed experiment",
    )
    return seed


def unique():
    return len(f.history((*prior.SEEDS, *SEEDS)))


if __name__ == "__main__":
    print("unique", unique())
    for seed, name in SEEDS.items():
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        obj = contract(seed)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
        print(seed, lab_plan.digest(obj))
