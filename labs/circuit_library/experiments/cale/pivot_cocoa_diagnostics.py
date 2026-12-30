"""Post hoc diagnostics. Keep every example and the original decisions intact."""

import json

import numpy as np

from experiments.cale import pivot_cocoa as p
from experiments.cale import pivot_cocoa_data as data
from experiments.cale.causal_stats import check


def concentration(target, estimate):
    check(target.shape == estimate.shape == (384,), "one full panel")
    sq = (estimate - target) ** 2
    total = float(sq.sum())
    check(np.isfinite(total) and total > 0, "nonzero error")
    return {
        "worst_item_share": float(sq.max() / total),
        "worst_four_share": float(np.sort(sq)[-4:].sum() / total),
        "rms": float(np.sqrt(total / len(target))),
    }


def divergence(tokens):
    # Same accuracy and even equal counts of gains can hide different choices.
    src, live = tokens["source"], tokens["live"]
    check(src.shape == live.shape == (1536,), "both panels and endings")
    return {
        "changed_from_source": int((src != live).sum()),
        **{
            k: int((live != v).sum())
            for k, v in tokens.items()
            if k.startswith("live_no_")
        },
    }


def inspect(root=p.ROOT):
    jobs, meta = data.load(root)
    r = json.loads((root / "pivot-cocoa.json").read_bytes())
    check(meta["hashes"] == r["hashes"] and r["spec"] == p.spec(), "same run")
    changes, failures = {}, {}
    for pair, g in (("AC", "c129"), ("BD", "c116")):
        for mat in p.MATRICES:
            tokens = {}
            for k in ("source", "live", "live_no_dot3", "live_no_dot03"):
                tokens[k] = np.concatenate(
                    [
                        data.read(jobs, i, "routes", g, "scores", mat + "_" + k)[
                            ..., 5
                        ].ravel()
                        for i in range(1, 32, 2)
                        if p.PANELS[i // 8].startswith(pair)
                    ]
                )
            changes[pair + "." + mat] = divergence(tokens)

    # Inspect the two endpoint failures common to both uncompressed formats.
    for panel, letter, cue, kind in (
        ("AC1", "A", "first", "scale1"),
        ("AC2", "C", "last", "direct"),
    ):
        start = p.PANELS.index(panel) * 8 + int(cue == "last")
        pos = panel.index(letter)
        frames = [
            data.extract(jobs, i, "c116", "raw", "own")
            for i in range(start, start + 8, 2)
        ]

        values = {
            k: np.concatenate([f[k][:, pos] for f in frames])
            for k in ("rows", "forecast", "norms")
        }
        tag = f"{panel}.{letter}.c116.raw.{cue}.own"
        row = r["panels"][tag]
        for method in ("fp32", "fp64"):
            j = p.METHODS.index(method)
            if kind == "direct":
                grid = values["rows"]
                y = grid[:, 1] - grid[:, 0]
                est = values["forecast"][:, j, p.TARGETS.index(kind)]
                ref = row["signals"][kind][method]
            else:
                norms = values["norms"][:, 1]
                y = norms[:, 4] - norms[:, 3]
                est = norms[:, 5 + j]
                ref = row["inverse"][1][method]
            z = concentration(y, est)
            check(
                not ref["pass"] and abs(z["rms"] - ref["error_rms"]) < 1e-12,
                "same failed endpoint",
            )
            failures[tag + "." + kind + "." + method] = z
    return {"top_token_differences": changes, "error_concentration": failures}


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2, allow_nan=False))
