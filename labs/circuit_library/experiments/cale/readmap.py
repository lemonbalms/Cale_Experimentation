"""244–245. Exploratory intervention on physical value-projection parameters."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight, trio_plan
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

ROOT = trio_plan.ROOT
PANELS = {
    s: "readmap-" + str(study) + tag
    for study, group in ((244, "237"), (245, "238"))
    for s, tag in zip(trio_plan.COHORTS[group], "ab", strict=True)
}
SITES = (27, 31, 35)
LOCATIONS = {"all": SITES, **{str(i): (i,) for i in SITES}}
EDITS = ("erase", "sham1", "sham2")
TAGS = {"clean": (), "restore": SITES} | {
    f"{kind}.{key}": sites for kind in EDITS for key, sites in LOCATIONS.items()
}
CONDITIONS = ("0", "1", "2", "3", "l", "u1")
RULES = {
    "origin": "Exploration using old lists only. No new confirmation. No head scan. Use only the existing 237/238 prompts. Do not use results of the fresh 242/243 comparisons to pick weights, rank or controls.",
    "source": "Capture U (55) inputs to each actual v_proj in the L and R trajectories. Replay four original placements plus L and R from 237 and 238 exactly. Use only 237 to fit the readout. Never export tensors.",
    "fit": "A signed letter contrast matrix with rows B-A,C-A,D-A,C-B,D-B,D-C. Per site average R minus L in 16 trials of each pair. Fit a centered four-letter embedding by multiplying by incidence transpose and dividing by 4. Orthonormalize B-A,C-A,D-A fitted rows in that order. Freeze all three dimensions regardless of fit. Compare energy of input changes in the fixed space on 238 for artificial U edits, first-slot natural relabelings and alternate placement. Include two orthogonal shams.",
    "edit": "On independent copies of each full BF16 W_V, across all positions, remove (W P) P^T or (W P) Q^T for either of two orthogonal three-dimensional complements Q. Identical output factors and rank before casting. Seeds 300017 + layer, deterministic Gaussian QR. Require actual post-rounding Frobenius edit ratios within 2%, residual target response under 5% relative to W P, both sham changes to W P below 5%. Record changed counts. Reconstitute edited matrices using CPU XOR patches and check all weights, restored trajectories and final scores bit for bit. No output intervention during native trials.",
    "comparison": "First all three sites then each individually. Compare clean effect and target against both shams separately. Measure R minus L preference for new over original label and joint L-old/R-new wins. Measure first and second native position correctness and strongest competitor margins separately. Report changes by pair. A loss limited to R/L establishes no dependence in unmodified prompts. No threshold-based selection or confirmatory claim. Reuse of 238 for diagnostics limits generalization.",
    "panels": PANELS,
    "tags": TAGS,
    "conditions": CONDITIONS,
    "inputs": lab_plan.digest(trio_plan.RULES),
}


def source(root, seed, job):
    key = f"{trio_plan.SEEDS[seed]}/edit-{job}.json"
    prior = preflight.read(ROOT / "trio-report.json")
    raw = preflight.read(root / key)
    check(
        prior["rules"] == RULES["inputs"]
        and lab_plan.digest(raw) == prior["hashes"][key]
        and raw["seed"] == seed
        and raw["job"] == job
        and raw["blocks"] == list(range(job, 48, 3)),
        "source",
    )
    return raw


def verify(scores, prior, fitting):
    check(set(scores) == ({"clean"} if fitting else set(TAGS)), "arms")
    for v in scores.values():
        check(
            set(v) == set(CONDITIONS)
            and np.shape(list(v.values())) == (6, 4)
            and np.isfinite(list(v.values())).all(),
            "conditions",
        )
    check(scores["clean"] == {k: prior[k] for k in CONDITIONS}, "clean score")
    if not fitting:
        check(scores["clean"] == scores["restore"], "restored score")


def read(root, seed, job):
    path = f"{PANELS[seed]}/map-{job}.json"
    raw = preflight.read(root / path)
    src = source(root, seed, job)
    check(
        raw["seed"] == seed
        and raw["job"] == job
        and raw["source"] == lab_plan.digest(src)
        and raw["rules"] == lab_plan.digest(RULES)
        and raw["blocks"] == src["blocks"]
        and len(raw["rows"]) == 16,
        "pairing",
    )
    for z, ref in zip(raw["rows"], src["results"], strict=True):
        verify(z, ref["scores"], seed in trio_plan.COHORTS["237"])
    return path, raw


def collect(root, group):
    hashes = {}
    rows = []
    extra = []
    for seed in trio_plan.COHORTS[group]:
        panel = [None] * 48
        for j in range(3):
            path, raw = read(root, seed, j)
            hashes[path] = lab_plan.digest(raw)
            panel[j::3] = raw["rows"]
            extra.append(raw)
        rows.extend(panel)
    return rows, hashes, extra


def calibration(root):
    _, hashes, logs = collect(root, "237")
    for raw in logs:
        check(
            set(raw["private"]) == set(map(str, SITES))
            and all(len(bytes.fromhex(v)) == 32 for v in raw["private"].values()),
            "source signatures",
        )
    return {"rules": lab_plan.digest(RULES), "hashes": hashes}


def measure(rows, y, tag):
    z = {k: np.array([r[tag][k] for r in rows]) for k in CONDITIONS}
    a, b = y[:, 0], y[:, 1]
    pref = z["u1"] - z["l"]
    n = np.arange(len(a))
    gap = pref[n, b] - pref[n, a]
    l = strength(z["l"], a)
    u = strength(z["u1"], b)
    joint = (l["choice"] > 0) & (u["choice"] > 0)
    native = [strength(z[str(i)], y[:, i]) for i in range(4)]
    native_margin = np.array([v["margin"] for v in native])
    wins = np.array([v["choice"] > 0 for v in native])
    return gap, joint, wins, native_margin


def summarize(rows, y, tag, clean):
    gap, joint, wins, margins = measure(rows, y, tag)

    def mu(a):
        return round(float(a.mean()), 8)

    return {
        "swing": mu(gap),
        "joint": int(joint.sum()),
        "lost": int((clean[1] & ~joint).sum()),
        "new": int((joint & ~clean[1]).sum()),
        "wins": wins.sum(1).tolist(),
        "margins": [mu(m) for m in margins],
        "lost_native": (clean[2] & ~wins).sum(1).tolist(),
        "gained_native": (wins & ~clean[2]).sum(1).tolist(),
        "pair_losses": {
            pair: mu((clean[0] - gap)[i::6]) for i, pair in enumerate(trio_plan.PAIRS)
        },
    }


def main(root):
    base = calibration(root)
    check(base == preflight.read(ROOT / "readmap-fit.json"), "fit changed")
    rows, hashes, logs = collect(root, "238")
    prompts = [x for s in trio_plan.COHORTS["238"] for x in trio_plan.generate(s)]
    y = np.array([x["prompt_gold"] for x in prompts]).reshape(96, 4)
    check(
        set(logs[0]["basis"]) == set(map(str, SITES))
        and all(
            log["basis"] == logs[0]["basis"] and log["fit"] == lab_plan.digest(base)
            for log in logs
        ),
        "matrix drift",
    )
    for v in logs[0]["basis"].values():
        check(
            len(set(v["spaces"])) == 3
            and len(v["lengths"]) == len(v["modified"]) == 3
            and min(v["modified"]) > 0
            and max(v["modified"]) <= int(np.prod(v["shape"]))
            and len(v["shape"]) == 2
            and len(v["control_response"]) == len(v["ratios"]) == 2
            and np.allclose(
                np.array(v["lengths"][1:]) / v["lengths"][0],
                v["ratios"],
                atol=1e-9,
                rtol=0,
            )
            and v["residual"] < 0.05
            and max(v["control_response"]) < 0.05
            and all(abs(a - 1) <= 0.02 for a in v["ratios"]),
            "parameters",
        )
    geometry = {}
    for i in SITES:
        values = np.array([d["energy"][str(i)] for d in logs])
        check(values.shape == (6, 16, 3, 3), "energy shape")
        energies = values.reshape(96, 3, 3)
        check(
            np.isfinite(energies).all()
            and energies.min() >= 0
            and energies.max() < 1 + 1e-7,
            "projection",
        )
        check((energies.sum(2) <= 1 + 1e-7).all(), "orthogonal energy")
        geometry[str(i)] = energies.mean(0).round(8).tolist()
    clean = measure(rows, y, "clean")
    return {
        "rules": lab_plan.digest(RULES),
        "hashes": hashes,
        "fit": lab_plan.digest(base),
        "basis": logs[0]["basis"],
        "energy": geometry,
        "effects": {t: summarize(rows, y, t, clean) for t in TAGS},
    }


if __name__ == "__main__":
    print(json.dumps(main(ROOT), indent=2, allow_nan=False))
