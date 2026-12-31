"""Exploratory only. Check whether changing K reverses the Q by V interaction."""

import json

import numpy as np

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_fjord_verify as verify
from experiments.cale.causal_stats import check


def joint(gaps):
    """Rows are the 16 masks in Q, G, K, V bit order. Return [K, G, item]."""
    check(gaps.shape == (16, 96) and np.isfinite(gaps).all(), "factor grid")
    by_v_k_g_q = gaps.reshape(2, 2, 2, 2, 96)
    # A drop in target gap counts positive, hence the leading minus sign.
    return -np.diff(np.diff(by_v_k_g_q, axis=0), axis=3)[0, :, :, 0, :]


def flips(effects):
    """Keep individual transitions separate from changes of condition means."""
    check(effects.shape == (16, 2, 96) and np.isfinite(effects).all(), "conditions")
    means = effects.mean(axis=2)
    return {
        "original_key": float(means[:, 0].mean()),
        "swapped_key": float(means[:, 1].mean()),
        "conditions": int(((means[:, 0] < 0) & (means[:, 1] > 0)).sum()),
        "inputs": int(((effects[:, 0] < 0) & (effects[:, 1] > 0)).sum()),
    }


def run(root=p.ROOT):
    jobs, identity = verify.load(root)
    doc = json.loads((root / "pivot-fjord.json").read_bytes())
    check(all(doc[k] == v for k, v in identity.items()), "different run")
    groups = {}
    check(len(doc["rows"]) == 48, "missing cells")
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        c = p.indices(i)[1]
        check((row["row"], row["placement"], row["context"]) == (i, z, c), "pair")
        for mode in p.READS:
            for h in p.HEADS:
                gaps = []
                for mask in range(16):
                    key = p.arm(h, mask)
                    # These are means and counts within a condition, so the
                    # original worker order is sufficient across all masks.
                    y = np.vstack([np.asarray(j[i][mode][key])[z::2, :2] for j in jobs])
                    gaps.append(y[:, 0] - y[:, 1])
                    reported = row[mode]["means"][key]
                    check(abs((gaps[0] - gaps[-1]).mean() - reported) < 1e-8, "gap")
                effect = joint(np.stack(gaps))
                for gate in (0, 1):
                    groups.setdefault((c, mode, h, gate), []).append(effect[:, gate])
    return [
        {"context": c, "read": mode, "head": h, "gate_swap": gate, **flips(np.stack(v))}
        for (c, mode, h, gate), v in sorted(groups.items())
    ]


if __name__ == "__main__":
    print(json.dumps({"exploratory": True, "groups": run()}, allow_nan=False))
