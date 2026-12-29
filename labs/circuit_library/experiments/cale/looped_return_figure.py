"""Build a self-contained comparison of the measured paths, including failures."""

import json
import sys
from pathlib import Path

from experiments.cale import looped_return_full as z

ROOT = Path(__file__).parent


def build(path):
    full = json.loads((ROOT / "looped-return-full.json").read_text())
    locks = json.loads((ROOT / "looped-return-predictions.json").read_text())
    small = json.loads((ROOT / "looped-return.json").read_text())
    question = z.r.inputs(5)[34]
    net = z.r.d.m.read(path)
    data = {"q": [question, full["example"]], "examples": {}}
    matrix = small["tests"][1]["matrix"]
    for name, (order, reverse) in z.ARMS.items():
        big = full["results"][name]
        if big["observed"] != locks["arms"][name]["predicted"] or big["errors"]:
            raise ValueError("mismatch")
        example = z.r.forward(z.r.edit(net, order, reverse), [question], 5)[0]
        if example != z.r.simulate(
            question, 5, z.r.distances(question, 5), order, reverse
        ):
            raise ValueError("unexpected example")
        row = next(item for item in matrix if item["order"] == list(order))
        case = next(item for item in row["trials"] if item["read"] == list(reverse))
        data["examples"][name] = {
            "grid": [example, big["example"]],
            "solved": [case["solved"], big["correct"]],
            "order": order,
            "read": reverse,
        }
    template = (ROOT / "looped_return_view.html.in").read_text()
    return template.replace(
        "@@DATA@@", json.dumps(data, separators=(",", ":"))
    ).rstrip()


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
