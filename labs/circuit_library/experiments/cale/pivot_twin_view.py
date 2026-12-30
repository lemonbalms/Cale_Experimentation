"""Bundle only the measured cells and the paired transfer summaries for offline review."""

import hashlib
import json

from experiments.cale import pivot_twin as p
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    data = {"site": p.SITE, "labels": p.prev.SITES, "studies": {}}
    for n, key, previous, spec in (
        (401, "cube", "lexeme", p.prev),
        (402, "twin", "cube", p),
    ):
        report = preflight.read(root / f"pivot-{key}.json")
        check(
            report["spec"] == spec.spec()
            and report["hashes"][f"pivot-{previous}.json"] == spec.PRIOR,
            "sealed plan",
        )
        expected = {f"pivot-{previous}.json"} | {
            f"pivot-{i}/{name}-{j}.json"
            for i, name in ((n, key), (n - 1, previous))
            for j in range(3)
        }
        check(
            set(report["hashes"]) == expected
            and all(
                hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
                for path, digest in report["hashes"].items()
            ),
            "sealed inputs",
        )
        cases = {}
        for label, row in report["cells"].items():
            case = {"values": {}, "shares": {}}
            case["wins"] = [
                {
                    mode: row["last"]["scores"][p.prev.score_key(i, mode)]["J"]["wins"]
                    for mode in p.prev.MODES
                }
                for i in range(64)
            ]
            for metric, rec in row["summary"]["J"].items():
                # Use the mean of the paired contrasts directly. Subtracting
                # separate means can round the last displayed digit differently.
                check(len(rec["values"]) == 64, "complete scores")
                case["values"][metric] = rec["values"]
                case["shares"][metric] = {
                    k: rec["summary"]["share." + k] for k in p.prev.SITES
                }
            if n == 402:
                case["parts"] = {
                    word: {
                        metric: {
                            part: row["additional"]["tests"][
                                f"{word}.{metric}.{part}.pos"
                            ]["mean"]
                            for part in (
                                "whole",
                                "center",
                                "difference",
                                "length",
                                "direction",
                            )
                        }
                        for metric in case["shares"]
                    }
                    for word in ("Reply", "Answer")
                }
                case["checks"] = row["additional"]["verdict"]
            cases[label] = case
        check(len(cases) == 4, "panels")
        data["studies"][key] = cases
    template = (root / "pivot-twin.html.in").read_text(encoding="utf-8")
    check(template.count("@@RESULTS@@") == 1, "one insertion")
    return template.replace(
        "@@RESULTS@@",
        json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


if __name__ == "__main__":
    print(build(), end="")
