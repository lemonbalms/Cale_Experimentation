"""Trace direct contributions to the frozen R1 direction in native forward passes."""

from experiments.cale import causal_crosscue as prior

NAME = "originscan-104"
SEED = 280157
BATCH = 8
weight = prior.weight
project = prior.project
ARMS = ()
RULES = {k: prior.RULES[k] for k in ("model", "fit", "basis")} | {
    "seed": SEED,
    "tokens": prior.fit.HASHES[SEED],
    "arms": [],
    "measurement": "On 48 new lists, both endings, four receivers, take native differences 부터 minus 에서. At L0-19 project each realized post-addition contribution onto frozen L19 R1 direction mu, normalized by its squared norm. Keep list and option terms separately. Check telescoping from initial embedding through any PLE contribution, gated attention, and gated MoE to L19 after BF16 additions. No final answers used.",
    "heads": "For each head in each attention output projection, compute its direct contribution to that signed scalar using actual input to the projection and its per-example four injection weights. Explicitly track residual between summed head contributions in float64 and measured write after BF16 arithmetic. Check measured outputs before and after gating. No per-head causal interpretation from dot products.",
    "selection": "In the scan only, separately rank 20 attention writes, 20 MoE writes and every attention output head, maximizing the minimum of R1 and R1 minus the other three receivers' mean over each ending and panel (8 margins). Tie break ascending layer then head. Require positive minima to nominate. Store candidate before replication. In replication evaluate these same nominees without reselection; each of both contrasts in both endings needs both panel means and paired 10000-draw stratified two-sided 98.3333% interval lower bound positive (three candidates). Record nearest two other same-projection heads by weight Frobenius norm for future matched intervention. No answer effect or weight storage inferred.",
}


def rows():
    return prior.fit.fresh(SEED)


def contract():
    return prior.fit.prior.screen.design.seal(rows(), RULES)
