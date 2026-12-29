"""Factor the L19 MoE write at fixed edited input after a locked L18 ablation."""

from experiments.cale import causal_headjoint as source

NAME = "writeparts-112"
SEED = 280168
BATCH = source.BATCH
weight = source.weight
project = source.project
SETS = source.SETS
PARENTS = {
    "headjoint-110": "fa19fb486b601915325d2406008c6d342fe010a57f77f59e7b9e1976fa619bba",
    "jointcheck-111": "a786020c8c717289069b4d3dd4d81b640c44670248ddae43c9959c85d8d1ac6a",
}
EDGES = {
    "total": ("00", "11"),
    "f0": ("00", "10"),
    "f1": ("01", "11"),
    "g0": ("00", "01"),
    "g1": ("10", "11"),
}
DRAWS = 100000
RNG = 291953
MULTIPLICITY = 30
ROT = ("rot1", "rot2")


def cell(bits, group="target"):
    return ("four" if bits == "11" else "pair" + bits) + "_" + group


CELLS = tuple(cell(x, k) for k in SETS for x in ("00", "10", "01", "11"))
REPLAYS = tuple((g + "_target", "replay_" + g) for g in source.BLOCKS)
ARMS = (
    ("base", "noop", "restore", "one_target", "three_target")
    + CELLS
    + tuple(r + "_" + k for k in EDGES for r in ROT)
    + tuple(b for a, b in REPLAYS)
)
RULES = {k: source.RULES[k] for k in ("model", "fit", "basis", "heads")} | {
    "parents": PARENTS,
    "seed": SEED,
    "tokens": source.prior.fit.HASHES[SEED],
    "arms": list(ARMS),
    "edges": {k: list(v) for k, v in EDGES.items()},
    "design": "Require both parent trials to pass full loss and amplification at L19. Keep original BF16 L18/L19 early branches and batch sizes. Remove all four output-column sets separately for target and two fixed comparison groups. Keep L19 edited pre-addition state and all other tokens fixed. Cross f (mlp output after expert aggregation) and g (mlp_hyper_connection injection weights across four streams) from native 0 and edited 1. Rebuild each product on 43 list and option tokens. Verify exact replay, weight restoration and final scores. Compare realized BF16 with double precision multiplication and addition on the same observed inputs. Do not infer unquantized network behavior.",
    "controls": "For every edge x->y also rotate y relative to x twice in signed coordinate groups matched on absolute x, preserving per-token realized perturbation lengths. Include zero changes. Keep all four receivers, both suffixes and endings, no selection. Report all positions, ties and real changes. No attribution to specific experts or the MoE router.",
    "effects": "R1 contrasts are 부터 minus 에서, on L19 normalized mu projection, final last minus first logit, and signed winner (+1 last, -1 first, 0 other/tie). Natural loss=base minus 11. Each edge is left minus right. Amplification=00 minus 11. Test either sign of f or g on both backgrounds, and either sign of interaction f1-f0 (=g1-g0), using paired comparison groups and both sets of rotated interaction differences. Test dominance of a positive factor by subtracting the absolute other factor on all four background combinations, including comparison and rotated groups before taking absolute controls. Loss needs positive native and both matched group controls. All other claims require passing loss and amplification and exceeding absolute paired effects of each comparison group and both rotations. Dominance requires that factor pass positive first. Each projection claim must also hold in the unrounded local calculation with the same realized rotation controls.",
    "inference": "30 conjunction hypotheses, ten per endpoint: loss, amplification, positive/negative f and g, interaction in each direction, and two dominance directions. For each constituent require two positive panel means and lower quantile 0.025/30 > 0 on 100000 paired bootstrap samples within 24+24 lists, seed 291953. Round numerical summaries to 10 decimals before decisions. Require both endings in both independent cohorts. Only a factor passing signal, logit and winner with same direction advances to downstream tests.",
}


def rows():
    return source.prior.fit.fresh(SEED)


def contract():
    return source.prior.fit.prior.screen.design.seal(rows(), RULES)
