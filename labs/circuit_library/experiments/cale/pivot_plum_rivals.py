"""Post hoc descriptive check of changing competitors with fixed host targets."""

import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_plum as p
from experiments.cale import pivot_plum_data as data
from experiments.cale.causal_stats import check


def count(values, answer, other):
    # Pick the recorded highest non-target token. Ties follow the model's top two.
    rival = np.where(values[:, 5] == answer, values[:, 6], values[:, 5])
    best = np.where(values[:, 5] == answer, values[:, 8], values[:, 7])
    loss = best - values[:, 9]
    check((loss >= 0).all() and (rival != answer).all(), "rival identity")
    return {
        "n": len(loss),
        "peer": int(sum(rival == other)),
        "strictPeerWin": int(
            sum((values[:, 5] == other) & (values[:, 7] > values[:, 8]))
        ),
        "peerAboveFrozen": int(sum(values[:, other - 32] > values[:, 9])),
        "stronger": int(sum(loss > 0)),
        "penalty": float(loss.mean()),
    }


def main(root=p.ROOT):
    jobs, meta = data.load(root)
    report = json.loads((root / "pivot-plum.json").read_bytes())
    check(report["hashes"] == meta["hashes"], "same inputs")
    totals = defaultdict(lambda: defaultdict(list))
    for i in range(1, 32, 2):
        panel = p.PANELS[i // 8]
        for group in p.GROUPS:
            for key in ("host", "m15", *p.CUTS):
                v = data.read(jobs, i, "routes", group, "scores", key)
                for side, c in enumerate(panel[:2]):
                    totals[f"{panel}.{c}.last.{group}"][key].append(v[:, side])
    result = {}
    for tag, table in totals.items():
        panel, c, _, _ = tag.split(".")
        own = ord(c) - 33
        other = ord(next(x for x in panel[:2] if x != c)) - 33
        obs = {
            key: count(np.concatenate(arrays), own, other)
            for key, arrays in table.items()
        }
        check(
            obs["host"]["penalty"] == 0 and all(v["n"] == 384 for v in obs.values()),
            "host",
        )
        t = report["intervals"][tag]
        for key in p.CUTS:
            observed = t[key + ".margin"][0] - t[key + ".fixed"][0]
            expected = obs["m15"]["penalty"] - obs[key]["penalty"]
            check(abs(observed - expected) < 1e-10, "competitor contribution")
        result[tag] = obs
    return result


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
