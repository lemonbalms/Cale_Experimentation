"""Render the upstream survey and the held-out paths with no network dependencies."""

import hashlib
import json

from experiments.cale import pivot_port as p
from experiments.cale import pivot_turn as turn
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=p.ROOT):
    screen = root / "pivot-ledger.json"
    gate = preflight.read(screen)
    validation = preflight.read(root / "pivot-port.json")
    repeat = preflight.read(root / "pivot-turn.json")
    check(
        repeat["spec"] == turn.spec()
        and all(
            repeat["hashes"][name] == validation["hashes"][name]
            for name in validation["hashes"]
            if name.startswith("pivot-386/")
        )
        and gate["selection"] == p.SITE
        and gate["spec"] == p.ledger.spec()
        and validation["spec"] == p.spec()
        and validation["hashes"]["pivot-ledger.json"]
        == hashlib.sha256(screen.read_bytes()).hexdigest(),
        "reports",
    )
    groups = {"original": validation["groups"], **repeat["groups"]}
    summary = {
        site: {
            name: {
                k: {field: v for field, v in m.items() if field != "tests"}
                for k, m in frames.items()
            }
            for name, frames in panels.items()
        }
        for site, panels in groups.items()
    }
    data = json.dumps(
        {
            "gate": gate["data"],
            "sites": p.ledger.WRITES,
            "summary": summary,
            "sensitivity": repeat["sensitivity"],
        },
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (root / "pivot-port.html.in").read_text()
    styles = (
        (root / "pivot-atlas.html.in")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    check("<" not in data and template.count("@@DATA@@") == 1, "safe payload")
    return template.replace("@@DATA@@", data).replace("@@STYLE@@", styles)


if __name__ == "__main__":
    print(build(), end="")
