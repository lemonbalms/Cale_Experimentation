"""Offline panel for the measured layer-39 paths and projected input rows."""

import hashlib
import json

from experiments.cale import pivot_willow as p
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    report = json.loads((root / "pivot-willow.json").read_bytes())
    check(
        report["count"] == 12448
        and report["spec"] == p.spec()
        and len(report["frames"]) == 12,
        "analysis",
    )
    for name, sha in report["hashes"].items():
        check(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, "source hash"
        )
    frames = {}
    for name, v in report["frames"].items():
        row = {"original": sum(y for _, y in v["last"]["base"]["wins"])}
        for k in p.LEVELS:
            a = v[k]
            row[k] = {}
            row[k]["reader"] = [
                sum(a[cue]["data"]["original"][field]["correct"])
                for cue, field in (
                    ("responses", "native_sign"),
                    ("first", "native_sign"),
                    ("responses", "changed_sign"),
                )
            ]
            for path in p.PATHS:
                z = a[path]
                s = z["choices"]["last"]

                def item(tag, s=s):
                    return [s[tag]["gap"][1], s[tag]["C"][1], s[tag]["T"][1]]

                groups = {}
                for label in ("one", "seven"):
                    b = z["groups"][label]
                    groups[label] = [
                        b["loss"][1],
                        b["alone"][1],
                        b["selective"],
                        b["recovery"]["restored"][1],
                    ]
                row[k][path] = {
                    "states": {
                        tag: item(tag)
                        for tag in (
                            "15",
                            "value",
                            "drop.one",
                            "drop.seven",
                            "drop.eight",
                            "keep.one",
                            "keep.seven",
                            "keep.eight",
                        )
                    },
                    "groups": groups,
                    "joint": z["factorial"]["others_changed"]["changes"]["interaction"][
                        1
                    ],
                    "weights": {
                        part: [
                            u["raw"][1],
                            u["adjusted"]["shield"][1],
                            u["adjusted"]["plain"][1],
                            u["positive"],
                        ]
                        for part, u in z["weights"].items()
                    },
                }
            row[k]["matched"] = a["margins"]["matched"]["count"]
        frames[name] = row
    template = (root / "pivot-willow.html.in").read_text()
    check(template.count("@@DATA@@") == 1, "template")
    return template.replace(
        "@@DATA@@",
        json.dumps(frames, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
