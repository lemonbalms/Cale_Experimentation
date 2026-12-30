"""Render a standalone Korean guide to the observed and intervened writes."""

import json

from experiments.cale import pivot_thyme as p
from experiments.cale.causal_stats import check


def build(report, root=p.ROOT):
    check(report["tails"] == p.TAILS and len(report["traces"]) == 8, "complete family")
    data = {
        "traces": {},
        "frames": {},
        "paired": report["paired"],
        "panels": report["panels"],
        "steps": p.STEPS,
        "words": p.WORDS,
    }
    for k, terms in report["traces"].items():
        data["traces"][k] = {
            e: {part: v["shares"] for part, v in z.items()} for e, z in terms.items()
        }
    checks = {str(k): v for k, v in report["checks"].items()}
    for k, frame in report["frames"].items():
        info = checks[k.split(".")[0]]
        check(len(info["effects"]) == len(frame["mean"]), "effect inventory")
        selected = {
            name: values
            for name, values in zip(info["effects"], frame["mean"], strict=True)
            if name.endswith(".gap") or name.startswith("m1.")
        }
        data["frames"][k] = {
            "scores": frame["outcomes"],
            "signals": info["signals"],
            "delta": selected,
            "ok": info["gates"],
        }
    tpl = (root / "pivot-thyme.html.in").read_text()
    check(tpl.count("__RESULTS__") == 1, "viewer template")
    return tpl.replace(
        "__RESULTS__",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(json.loads((p.ROOT / "pivot-thyme.json").read_bytes())), end="")
