"""Post hoc only. Inspect the additive and joint disagreements, preserving stems."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_yew as p
from experiments.cale import pivot_yew_data as d
from experiments.cale.causal_stats import check


def misses(actual, alternative, target):
    """Classify a miss by whether the other endpoint itself beat the target."""
    a = d.margin(actual, target)
    b = d.margin(alternative, target)
    correct = 0 if target == 32 else 2
    pair = alternative[..., correct] - alternative[..., 2 - correct]
    mask = (a > 0) & (b <= 0)

    def count(ok):
        return int((mask & ok).sum())

    # Use equality to the lead for 'peer'. Another token can tie the peer.
    return {
        "count": int(mask.sum()),
        "lists": int(mask.any(0).sum()),
        "tie_peer": count((b == 0) & (pair == 0)),
        "tie_other": count((b == 0) & (pair != 0)),
        "lost_peer": count((b < 0) & (b == pair)),
        "lost_other": count((b < 0) & (b != pair)),
        "largest_deficit": float(np.max(np.where(mask, -b, 0.0))),
        "largest_gain": float(np.max(np.where(mask, a - b, 0.0))),
    }


def frequency(both, add):
    check(
        both.shape == add.shape == (4, 96) and not (add & ~both).any(),
        "same list events",
    )
    rng = np.random.default_rng(p.SEED)
    draw = rng.multinomial(96, np.full(96, 1 / 96), size=10000)
    n = draw @ both.sum(0)
    y = draw @ add.sum(0)
    check((n > 0).all(), "denominator too sparse")
    return [float(add.sum() / both.sum()), *np.quantile(y / n, [0.025, 0.975]).tolist()]


def main(root=p.ROOT):
    report = json.loads((root / "pivot-yew.json").read_bytes())
    jobs = []
    for j in range(3):
        path = f"pivot-481/yew-{j}.json"
        buf = (root / path).read_bytes()
        check(
            hashlib.sha256(buf).hexdigest() == report["hashes"][path], "worker identity"
        )
        jobs.append(json.loads(buf)["rows"])
    out = {}
    for i, panel in enumerate(p.PANELS):
        for letter in "AC":
            j = "AC".index(letter)
            target = 32 + j * 2
            tag = f"{panel}.axis.{letter}.last"

            def rows(side, *keys, i=i):
                return np.stack(
                    [
                        d.read(jobs, k, *keys)[:, side]
                        for k in range(i * 8 + 1, i * 8 + 8, 2)
                    ]
                )

            host, peer = [rows(q, "native") for q in (j, 1 - j)]
            final, mlp, both, add = [
                rows(1 - j, "probes", "axis", "mixers", "native", k)
                for k in (*p.BRANCHES, "add")
            ]
            eligible = (
                (d.margin(host, target) > 0)
                & (d.margin(peer, target) <= 0)
                & (d.margin(final, target) <= 0)
                & (d.margin(mlp, target) <= 0)
            )
            a, b = [np.where(eligible[..., None], v, peer) for v in (both, add)]
            # Outside the eligible set both are identical, so disagreements vanish.
            v = misses(a, b, target)
            u = misses(b, a, target)
            positive = eligible & (d.margin(both, target) > 0)
            shared = positive & (d.margin(add, target) > 0)
            stored = report["behavior"][tag]["restore.native"]
            check(
                v["count"] == stored["joint_not_add"]
                and u["count"] == stored["add_not_joint"]
                and positive.sum() == stored["joint_only"]
                and shared.sum() == stored["also_add"],
                "stored cells",
            )
            out[tag] = {
                "missed_by_add": v,
                "missed_by_joint": u,
                "fraction": frequency(positive, shared),
            }
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
