"""Recheck both audits before packing every score for offline exploration."""

import base64
import json
import zlib

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import match_data as data
from experiments.cale import match_factor as factor
from experiments.cale import match_plan as p
from experiments.cale import match_report as report
from experiments.cale.causal_stats import check

KEYS = ["base"] + [data.key(layout, arm) for arm in p.ARMS for layout in p.LAYOUTS]


def encode(x):
    """Group alternative layouts next to one another, retaining the exact BF16 bits."""
    scores = np.stack([x[k].reshape(-1, 4) for k in KEYS], axis=1)
    high = (scores.astype("<f4").view("<u4") >> 16).astype("<u2")
    check(
        np.isfinite(scores).all()
        and np.array_equal((high.astype("<u4") << 16).view("<f4"), scores),
        "lossy score",
    )
    raw = high.view("u1").reshape(-1, len(KEYS), 4, 2).transpose(3, 0, 1, 2)
    return base64.b64encode(zlib.compress(raw.tobytes(), level=9)).decode("ascii")


def rows(group):
    return [
        [r["id"], r["list"], r["letters"], r["options"], r["prompt_gold"], r["suffix"]]
        for s in p.COHORTS[group]
        for r in p.generate(s)
    ]


def pack_group(group, baseline, rec, secondary):
    entry = {"rows": rows(group), "modes": {}, "patterns": {}}
    pairs = {v: {} for v in p.LAYOUTS}
    for mode in p.MODES:
        x, y, refs = data.gather(group, mode, baseline)
        check(rec["inputs"][mode] == refs, "changed files")
        changed = mode.split("-")[0] in report.CHANGED
        for layout in p.LAYOUTS:
            stats, z = report.summarize(x, y, layout, changed)
            check(stats == rec["layouts"][layout]["modes"][mode], "summary")
            if mode.startswith("pair-"):
                pairs[layout][mode] = z
        entry["modes"][mode] = encode(x)
    for layout, items in pairs.items():
        summary = {}
        for arm in ("edit", "keep"):
            counts = {
                name: int(v.sum()) for name, v in factor.pattern(items, arm).items()
            }
            expected = secondary[layout]["counts"][arm]
            check(all(expected[k] == n for k, n in counts.items()), "pattern")
            summary[arm] = counts
        entry["patterns"][layout] = summary
    return entry


def payload():
    native = report.verified()
    primary = preflight.read(p.ROOT / "match-audit.json")
    secondary = preflight.read(p.ROOT / "match-factor.json")
    check(
        primary["rules"] == lab_plan.digest(p.RULES)
        and primary["native"] == lab_plan.digest(native)
        and secondary["original"] == lab_plan.digest(primary)
        and secondary["plan"] == lab_plan.digest(factor.PLAN),
        "audit references",
    )
    return {
        "keys": KEYS,
        "masks": p.MASKS,
        "sites": p.SITES,
        "layouts": p.LAYOUTS,
        "arms": p.ARMS,
        "joint": primary["joint"],
        "factor": secondary["joint"],
        "groups": {
            g: pack_group(g, native[g], primary["groups"][g], secondary["groups"][g])
            for g in p.COHORTS
        },
    }


def render(doc):
    template = (p.ROOT / "match_view.html.in").read_text()
    content = json.dumps(
        doc, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    return template.replace("__DATA__", content.replace("<", "\\u003c"))


if __name__ == "__main__":
    (p.ROOT / "match.html").write_text(render(payload()))
