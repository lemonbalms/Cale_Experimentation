"""One sealed development choice. Evaluate on new prompts and the 40-item legacy panel."""

import torch

from experiments.cale import (
    cross_domain,
    full,
    preflight,
)
from experiments.cale import wsp_edit as edit
from experiments.cale import wsp_plan as plan
from experiments.cale import wsp_search as search


def labels(sel):
    return list(
        dict.fromkeys(
            [
                "base",
                "off",
                "brief",
                sel["best_edit"],
                "random",
                "combined",
                sel["policy"],
                *sel["specialists"].values(),
            ]
            + ([sel["blend"], "shuffle"] if sel["blend"] else [])
        )
    )


def legacy():
    return [x for x in cross_domain.questions() if x["series"] == "test"]


def regression_labels(sel):
    return list(
        dict.fromkeys(
            ["base", "brief", sel["best_edit"], "random", "combined", sel["policy"]]
            + ([sel["blend"]] if sel["blend"] else [])
        )
    )


def evaluate(w):
    sel = search.selected(w.root)
    valid = edit.parent(w)
    if sel["parent"] != edit.packed_id(valid):
        raise ValueError("checkpoint changed")
    for entry in sel["assets"].values():
        search.fetch(w.root / "library", entry, valid)
    start = w.root / "opened.json"
    marker = {
        "selection": plan.digest(sel),
        "labels": labels(sel),
        "regression": regression_labels(sel),
    }
    if start.exists():
        if preflight.read(start) != marker:
            raise ValueError("cannot change tested candidates")
    else:
        full.dump(start, marker)
    guard = plan.panel(w.root, "guard")
    for name in marker["labels"]:
        search.run(w, "guard", guard, name, sel["recipes"][name], sel["assets"], valid)
    for name in marker["regression"]:
        for group in plan.DOMAINS[:2]:
            rows = [x for x in legacy() if x["split"] == group]
            search.run(
                w,
                "regression",
                rows,
                name + "-" + group,
                sel["recipes"][name],
                sel["assets"],
                valid,
            )
    full.dump(
        w.root / "complete.json",
        marker
        | {
            "peak_gib": [
                round(torch.cuda.max_memory_allocated(i) / 2**30, 4) for i in range(3)
            ]
        },
    )
    print("PASS evaluation", flush=True)
