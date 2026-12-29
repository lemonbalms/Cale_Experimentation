"""Keep post-design recipient-only checks separate from the preregistered outcomes."""

import json

import numpy as np

from experiments.cale import atlas_data as data
from experiments.cale import atlas_plan as p
from experiments.cale import lab_plan, legend_plan, preflight
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def main(root):
    original, hashes = data.load(root, "edit")
    check(
        preflight.read(root / "atlas-report.json")["hashes"] == hashes, "primary drift"
    )
    samples = {}
    manifests = {}
    for seed, name in p.SEEDS.items():
        text = [
            legend_plan.render(r, "tag")
            for i, r in enumerate(p.generate(seed))
            if i % 16 < 2
        ]
        rows = [None] * 48
        contract = None
        for job in range(3):
            path = f"{name}/replay-{job}.json"
            raw = preflight.read(root / path)
            manifests[path] = lab_plan.digest(raw)
            blocks = list(range(job, 48, 3))
            contract = contract or raw["input"]
            check(
                raw["input"] == contract
                and contract["lengths"] == [94]
                and contract["prompts"] == lab_plan.digest(text)
                and raw["calibration"] == lab_plan.digest(p.inputs()["calibration"])
                and raw["seed"] == seed
                and raw["blocks"] == blocks,
                "input drift",
            )
            for i, z in zip(blocks, raw["scores"], strict=True):
                expected = {"l"}
                for m in p.methods(p.PAIRS[i % 6]):
                    expected.update((m + ".alone", m + ".add"))
                check(
                    set(z) == expected
                    and all(
                        np.shape(v) == (4,) and np.isfinite(v).all() for v in z.values()
                    ),
                    "coverage",
                )
                for k, v in z.items():
                    if not k.endswith(".alone"):
                        check(
                            v == original[seed][i]["scores"][k],
                            "donor-free score mismatch",
                        )
                rows[i] = z
        samples[seed] = rows
    out = {}
    for g, ss in p.COHORTS.items():
        rows, y = data.group(samples, g)
        primary = [r for s in ss for r in original[s]]
        out[g] = {"l_replayed": len(rows)}
        for m in ("direct", "star"):
            indices = [i for i, r in enumerate(rows) if m + ".alone" in r]
            out[g][m] = {"n": len(indices)}
            scores = np.array([primary[i]["scores"][m + ".wrong"] for i in indices])
            wrong = np.array([ord(p.WRONG[p.PAIRS[i % 6]][1]) - 65 for i in indices])
            out[g][m]["chose_wrong_destination"] = int(
                (strength(scores, wrong)["choice"] > 0).sum()
            )
            for key, target in (("alone", "alone_new"), ("add", "with_l_new")):
                s = np.array([rows[i][m + "." + key] for i in indices])
                out[g][m][target] = int(
                    (strength(s, y[indices, 1])["choice"] > 0).sum()
                )
    return {"hashes": manifests, "groups": out}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
