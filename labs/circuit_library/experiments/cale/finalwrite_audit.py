"""Recount same-input rescues, exceptions and descriptive interactions."""

import json
from pathlib import Path

from experiments.cale import causal_finalwrite_report as rep
from experiments.cale import glyph_audit as previous
from experiments.cale.causal_stats import check

CURRENT = (rep.p, rep.rp)


def history():
    seen = previous.history()
    for m in previous.CURRENT:
        previous.region_audit.include(seen, m.rows())
    check(len(seen) == 4992, "previous studies")
    return seen


def compare(w, j, p):
    out = {}
    for tag, start in (("", "base"), ("r", "via")):
        x = w[start][:, j]
        full = w[tag + "carry"][:, j]
        changed = (x != full) & (x != 4) & (full != 4)
        row = {
            "moved": int(changed.sum()),
            "stable": int((x == full).sum()),
            "ties_changed": int(((x != full) & ~changed).sum()),
        }
        for name in p.SPLITS[1:]:
            trial = w[tag + name][:, j]
            row[name] = [
                int((changed & (trial == full)).sum()),
                int((changed & (trial == x)).sum()),
                int(((x == full) & (trial != full)).sum()),
            ]
        d = w[tag + "direct"][:, j] == full
        b = w[tag + "write"][:, j] == full
        row["patterns"] = [
            int((changed & mask).sum()) for mask in (d & ~b, b & ~d, d & b, ~d & ~b)
        ]
        check(sum(row["patterns"]) == row["moved"], "partition")
        out[start] = row
    return out


def interactions(v):
    result = []
    for j in range(2):
        arm = {}
        for prefix, start in (("", "base"), ("r", "via")):
            for label, src, key1, key2 in (
                ("total", "carry", "direct", "write"),
                ("parts", "write", "content", "inject"),
            ):
                e = (
                    v[prefix + src][:, j]
                    + v[start][:, j]
                    - v[prefix + key1][:, j]
                    - v[prefix + key2][:, j]
                )
                e = e.copy()
                e[..., 1 if not prefix else 0] *= -1
                arm[prefix + label] = {
                    "mean": float(e.mean()),
                    "absolute": float(abs(e).mean()),
                    "mean_by_cell": e.mean(0).tolist(),
                }
        result.append(arm)
    return result


def audit(root):
    out = previous.audit(root, CURRENT, rep.p, history(), compare, rep.geometry)
    for m in CURRENT:
        _rows, x, c, _, _ = rep.base.read(root / m.NAME, m, rep.FROZEN)
        for metric in rep.base.METRICS:
            values, _ = rep.base.values(x, c, metric)
            out["trials"][m.NAME][metric + "_interaction"] = interactions(values)
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).parent), indent=2, allow_nan=False))
