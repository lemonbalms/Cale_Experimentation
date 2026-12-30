"""Build an offline guide to the training ranks, competing scores and exact controls."""

import json

from experiments.cale import pivot_quill_path_report as path
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def build(root=path.p.ROOT):
    sources = {}
    parent = path.r.screen.raw.read(root / "pivot-quill.json", sources)
    extra = preflight.read(root / "pivot-quill-path.json")
    check(
        extra["hashes"]["pivot-quill.json"] == sources[root.name + "/pivot-quill.json"]
        and parent["spec"] == path.p.spec(),
        "report linkage",
    )
    data = {"weight": parent, "path": extra}
    body = json.dumps(data, separators=(",", ":"), allow_nan=False)
    template = (root / "pivot-quill.html.in").read_text()
    styles = (
        (root / "pivot-atlas.html.in")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    check("<" not in body and template.count("@@DATA@@") == 1, "safe data")
    return template.replace("@@STYLE@@", styles).replace("@@DATA@@", body)


if __name__ == "__main__":
    print(build(), end="")
