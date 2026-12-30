"""Render treatment, clamp, readout and paired contrast summaries without raw rows."""

import json

from experiments.cale import pivot_basil as p
from experiments.cale.causal_stats import check


def panel(report, checks, k):
    frame = report["frames"][k]
    audit = checks[k.split(".")[0]]
    keys = audit["effects"]
    check(len(keys) == len(frame["mean"]), "labels")
    selected = {
        key: [*frame["mean"][j], *(row[j] for row in frame["intervals"])]
        for j, key in enumerate(keys)
        if key.endswith(".gap") and key.startswith(("via.", "extra."))
    }
    return {
        "out": {
            path: {
                field: v[field]
                for field in ("peer", "gap", "strict", "partner", "target", "rival")
            }
            for path, v in frame["outcomes"].items()
        },
        "delta": selected,
        "toward": {
            name: [z[t]["toward"][0] for t in ("P", "T")]
            for name, z in audit["signals"].items()
        },
        "ok": audit["gates"],
        "geo": audit["geometry"],
    }


def build(report, root=p.ROOT):
    check(report["tails"] == p.old.TAILS and len(report["frames"]) == 64, "full report")
    check(
        report["spec"] == json.loads((root / "pivot-basil-inputs.json").read_bytes()),
        "549 inputs",
    )
    checks = {str(k): v for k, v in report["checks"].items()}
    data = {
        "frames": {
            k: panel(report, checks, k)
            for k in report["frames"]
            if int(k.split(".")[0]) % 8 in (0, 1, 6, 7)
        },
        "paired": report["paired"],
        "panels": report["panels"],
        "words": p.old.WORDS,
    }
    tpl = (root / "pivot-basil.html.in").read_text()
    check(tpl.count("__RESULTS__") == 1, "offline chart")
    return tpl.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-basil.json").read_bytes())), end="")
