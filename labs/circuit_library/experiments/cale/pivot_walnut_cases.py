"""Post-hoc decision boundaries. Keep these counts out of the registered tests."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from experiments.cale import pivot_walnut as p
from experiments.cale.causal_stats import check


def compare(s, idx):
    y = np.asarray(s)[idx]
    win = y[:, 5] == 32
    best = np.where(win, y[:, 8], y[:, 7])
    return np.column_stack(
        (
            y[:, 2] - y[:, 0],
            y[:, 0] - best,
            win & (y[:, 7] > y[:, 8]),
            y[:, 0] > y[:, 2],
            (y[:, 5] == 34) & (y[:, 7] > y[:, 8]),
            y[:, 7] == y[:, 8],
        )
    )


def describe(z):
    check(len(z) == 96, "one C recipient per stem")
    return {
        "C_minus_A": float(z[:, 0].mean()),
        "A_margin": float(z[:, 1].mean()),
        "A_wins": int(z[:, 2].sum()),
        "A_above_C": int(z[:, 3].sum()),
        "C_wins": int(z[:, 4].sum()),
        "ties": int(z[:, 5].sum()),
    }


def main(root=p.ROOT):
    ref = json.loads((root / "pivot-walnut.json").read_bytes())
    check(ref["spec"] == p.spec(), "frozen trial")
    events = []
    frames = defaultdict(lambda: defaultdict(list))
    for j in range(3):
        file = f"pivot-537/walnut-{j}.json"
        buf = (root / file).read_bytes()
        check(hashlib.sha256(buf).hexdigest() == ref["hashes"][file], "worker")
        job = json.loads(buf)
        for i, row in enumerate(job["rows"]):
            s = row["routes"]["cube"]["scores"]
            if i < 16 and i % 2:
                start = i // 8 * 96
                pairs = p.pairs()[start + j : start + 96 : 3]
                idx = [2 * k + int(a[-1] != "C") for k, (a, _) in enumerate(pairs)]
                check(all(pairs[n // 2][n % 2][-1] == "C" for n in idx), "C ending")
                for key in (
                    "host",
                    "P.skip",
                    "PT.skip",
                    "PR.skip",
                    "PTR.skip",
                    "PT_P.plus.skip",
                    "PT_P.minus.skip",
                ):
                    frames[i][key].append(compare(s[key], idx))
            for n, (a, b) in enumerate(
                zip(s["host"], s["reader.actual.host"], strict=True)
            ):
                if a[5] != b[5] or a[7] == a[8] or b[7] == b[8]:
                    events.append(
                        {
                            "frame": i,
                            "stem": 96 * (i // 8) + 3 * (n // 2) + j,
                            "side": n % 2,
                            "before": a[5:9],
                            "after": b[5:9],
                        }
                    )
        del job, buf
    return {
        "exploratory": True,
        "events": events,
        "C_to_A": {
            i: {k: describe(np.vstack(items)) for k, items in obs.items()}
            for i, obs in frames.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, indent=2))
