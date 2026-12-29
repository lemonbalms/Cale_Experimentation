"""Freeze fitted directions before running any test lists."""

import hashlib
from pathlib import Path

import numpy as np

from experiments.cale import causal_axis as p
from experiments.cale import full, lab_plan, preflight
from experiments.cale.causal_stats import check

FROZEN = "d350487fb73af2f4d41dc51412be3b4c3d95bdda4424b8bd620f72ccb5319ece"


SELECTION = "9cffe3f6f744a735c310e444899cc27a83033d4db3dcb2a9a2d813281de24850"


def discover(out):
    check(
        preflight.read(out / "rules.json") == p.contract()
        and lab_plan.digest(p.contract()) == FROZEN,
        "changed axis protocol",
    )
    rows = p.fit_rows()
    keyed = {}
    signatures = []
    for shard in p.weight.order.SHARDS:
        block = [x for x in rows if x["block"] % 3 == int(shard)]
        path = out / f"fit-{shard}.npz"
        with np.load(path, allow_pickle=False) as info:
            check(
                str(info["rows"]) == lab_plan.digest(block)
                and str(info["rules"]) == FROZEN,
                "wrong fitting split",
            )
            values = info["delta"]
            check(
                values.shape == (len(block), 128)
                and values.dtype == np.float32
                and np.isfinite(values).all(),
                "wrong activation shape",
            )
            keyed.update({x["id"]: y for x, y in zip(block, values, strict=True)})
        signatures.append(hashlib.sha256(path.read_bytes()).hexdigest())
    result = {"rules": FROZEN, "observations": signatures}
    for lang in ("ko", "en"):
        x = np.stack(
            [
                keyed[r["id"]]
                for r in rows
                if r["lang"] == lang and r["form"].endswith("right")
            ]
        )
        mean, basis = p.learn(x)
        result[lang] = {
            "mean": mean.tolist(),
            "basis": basis.tolist(),
            "movement": float(np.linalg.norm(x, axis=1).mean()),
            "norm": float(np.linalg.norm(mean)),
        }
    return result


def audit(out, expected):
    saved = preflight.read(out / "selection.json")
    check(lab_plan.digest(saved) == expected, "changed basis")
    repeat = discover(out)
    check(
        repeat["observations"] == saved["observations"]
        and repeat["rules"] == saved["rules"],
        "mismatched model inputs",
    )
    for g in ("ko", "en"):
        a, b = repeat[g], saved[g]
        check(np.allclose(a["mean"], b["mean"], atol=1.0e-6), "mean drift")
        for k in p.RANKS:
            x, y = (np.asarray(t["basis"][:k]) for t in (a, b))
            check(np.allclose(x.T @ x, y.T @ y, atol=1.0e-5), "subspace drift")
    return saved


if __name__ == "__main__":
    directory = Path(__file__).with_name(p.NAME)
    output = directory / "selection.json"
    check(not output.exists(), "basis already chosen")
    record = discover(directory)
    full.dump(output, record)
    print(lab_plan.digest(record))
    for g in ("ko", "en"):
        print(g, record[g]["norm"], record[g]["movement"])
    print("cosine", np.dot(record["ko"]["basis"][0], record["en"]["basis"][0]))
