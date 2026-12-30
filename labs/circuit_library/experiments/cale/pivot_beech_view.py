"""Local offline viewer of the matched question, dose and product crossovers."""

import hashlib
import json

from experiments.cale import pivot_beech as p
from experiments.cale.causal_stats import check


def compact(report):
    totals = {}
    for group in p.PANELS:
        for cue in ("first", "last"):
            frames = [
                frame["cues"][cue]
                for name, frame in report["frames"].items()
                if name.startswith(group + ".")
            ]
            check(len(frames) == 4, "four wordings")
            for k in p.DOSES:
                key = f"{group}.{k}.{cue}"
                source = [frame["arms"][k] for frame in frames]
                points = {}
                for intervention in source[0]["outcomes"]:
                    points[intervention] = {
                        field: sum(v["outcomes"][intervention][field] for v in source)
                        for field in ("before", "after", "lost", "gained", "ties")
                    }
                totals[key] = {
                    "points": points,
                    "gate": sum(
                        int(v["effects"]["foreign"]["S"]["valid"]) for v in source
                    ),
                    "steps": sum(v["geometry"]["steps"][0] for v in source) / 4,
                }
    return {
        "intervals": report["intervals"],
        "passed": report["passed"],
        "totals": totals,
    }


def build(root=p.ROOT):
    report = json.loads((root / "pivot-beech.json").read_bytes())
    check(report["spec"] == p.spec() and report["count"] == 45888, "manifest")
    for key, digest in report["hashes"].items():
        check(
            hashlib.sha256((root / key).read_bytes()).hexdigest() == digest, "evidence"
        )
    template = (root / "pivot-beech.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "single slot")
    return template.replace(
        "@@DATA@@",
        json.dumps(compact(report), separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
