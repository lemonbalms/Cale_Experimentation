"""Separate the cut inside one BD input from changes applied to the seven other inputs."""

from experiments.cale import lab_plan
from experiments.cale import single_plan as p
from experiments.cale.causal_stats import check

# Within each group of 8, row zero is BD, the second number is D.
GRID = tuple(f"{x}{y}" for y in (0, 3) for x in range(4))
REPLAY = ("00", "11", "22", "33")
SOLO = tuple(f"solo{x}" for x in range(4))
MODES = (*GRID, "11", "22", "mix", "reverse", *SOLO)
PROBES = ("in", "mix", "pre_moe", "expert_in", "route", "weights", "expert_out", "out")
RULES = {
    "scope": "Repeat the same 214/215 lists after finding different outputs for identical tokens in two different batches. No new independent lists. No intervention in the state or weights. No path promotion. Compare each 96-list cohort separately.",
    "revision": p.preflight.REVISION,
    "parent": lab_plan.digest(p.RULES),
    "modes": list(MODES),
    "design": "xy has BD boundary mask x at row 0, while the seven other diagnostic inputs all have mask y. Standard is 0. Both fused is 3. Keep row, other tokens, and order unchanged. 00 11 22 33 must exactly reproduce all eight recorded rows. Also present the target alone and put all four BD inputs in one batch along with AD0 AD3 CD0 CD3, then reverse the same batch. Report any permutation differences.",
    "tests": "At each of y=0 and y=3, solo and mix separately, require x=0,1,2 each exceed x=3 on D margin versus strongest rival and signed D win. Require more unique B under x=3 than x=0. Track nonadditivity (1+2-0-3) separately. Require same direction on all four 24-list strata and positive lower bound with original 100000 draws at 0.025/2048. Require both cohorts. Do not count reverse as an independent replication.",
    "peer": "For each x=0 and x=3, report the number of four-score changes, unique-winner/tie changes and changes in D margin from varying the seven peers, even when no significance is reached. For each metric require the target effect (0 minus 3) at both y to exceed the absolute peer effect for both x, averaging the paired differences across lists. Do not claim peer invariance.",
    "diagnosis": "Capture the earliest layer with different outputs for the same row zero between 00 vs 03 and 30 vs 33. Record differing positions and maximum absolute numerical differences of inputs, mixing, pre-MoE residual, expert inputs, sorted chosen indices and weights, expert outputs and layer outputs. No inference about the hardware kernel, training or storage from a first divergence.",
}


def layouts(rows, block):
    start = p.ROWS * block + p.MAIN
    batches = {m: list(range(start + 8 * m, start + 8 * m + 8)) for m in range(4)}
    for m, part in batches.items():
        check(
            [rows[i]["letters"][:2] for i in part]
            == ["BD", "DB", "AD", "DA", "CD", "DC", "BC", "CB"]
            and all(
                rows[i]["role"] == "failure"
                and rows[i]["mask"] == m
                and rows[i]["block"] == block
                and rows[i]["slot"] == 1
                for i in part
            ),
            "incorrect references",
        )
    out = {
        name: [batches[int(name[0])][0], *batches[int(name[1])][1:]]
        for name in (*GRID, "11", "22")
    }
    out["mix"] = [batches[i][0] for i in range(4)] + [
        batches[m][k] for k in (2, 4) for m in (0, 3)
    ]
    out["reverse"] = out["mix"][::-1]
    out.update({name: [batches[m][0]] for m, name in enumerate(SOLO)})
    check(
        tuple(out) == MODES and all(len(set(v)) == len(v) for v in out.values()),
        "duplicate",
    )
    return out


def contract(rows, ref, job):
    check(
        job in range(3)
        and ref["seed"] in p.SEEDS
        and ref["rows"] == lab_plan.digest(rows)
        and ref["rules"] == p.SIGNED[ref["seed"]],
        "source drift",
    )
    indices = list(range(job, 48, 3))
    return {
        "seed": ref["seed"],
        "job": job,
        "plan": lab_plan.digest(RULES),
        "reference": lab_plan.digest(ref),
        "blocks": indices,
        "layouts": lab_plan.digest([layouts(rows, b) for b in indices]),
    }
