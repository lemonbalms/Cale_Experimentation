"""Evaluate the frozen algebraic prediction against both held-out letter controls."""

import json

from experiments.cale import pivot_chord as p
from experiments.cale import pivot_hinge_report as hinge
from experiments.cale import preflight, trio_stats
from experiments.cale.causal_stats import check


def advantage(target, shared, scope):
    def drop(x):
        return x[scope]["native"] - x[scope]["remove"]

    return drop(target) - drop(shared)


def shared_tests(data, frame, index):
    def scores(group):
        return [data[group * 8 + frame + j][1] for j in range(2)]

    terms = {}
    for metric in ("loss", "cue"):
        y, z = (hinge.outcome(scores(i), metric, index) for i in range(2))
        for scope in p.prev.SCOPES:
            delta = advantage(y, z, scope)
            for tag, s in hinge.prev.cube.SIGNS:
                terms[f"{metric}.{scope}.shared.{tag}.margin"] = (s * delta, 0)
    return {
        k.removesuffix(".margin"): v
        for k, v in trio_stats.evaluate(terms, family=p.FAMILY).items()
    }


def replay(root, plan, key, num, diagnostics=None):
    check(
        plan.PANELS == p.PANELS and plan.FRAMES == p.FRAMES and plan.FAMILY == p.FAMILY,
        "comparison design",
    )
    jobs, hashes, fold = hinge.prev.load(
        root, plan, key, num, "ruler", hinge.validate, source_id=403
    )
    patches = [
        preflight.read(root / f"pivot-{num}/{key}-{i}.json")["patch"] for i in range(3)
    ]
    check(patches[0] == patches[1] == patches[2], "same predicted edit")
    ok = hinge.matrix(patches[0])
    data = [hinge.collect(jobs, i, plan) for i in range(24)]
    if diagnostics is not None:
        for i, (item, _) in enumerate(data):
            item["diagnostics"] = diagnostics([job[i] for job in jobs])
    frames = {
        panel + "." + ".".join(frame): data[8 * i + j][0]
        for i, panel in enumerate(p.PANELS)
        for j, frame in enumerate(p.FRAMES)
    }
    cells = {}
    for group, panel in enumerate(p.PANELS):
        for frame in range(0, 8, 2):
            for index, letter in enumerate(panel):
                result = hinge.analyze(data, group, frame, index, ok)
                if group == 0:
                    extra = shared_tests(data, frame, index)
                    result["tests"].update(extra)
                    valid = all(
                        data[i][0]["matched"] and data[i][0]["baseline"]["eligible"]
                        for i in range(8 + 4 * (frame // 4), 12 + 4 * (frame // 4))
                    )
                    for scope, decision in result["verdict"].items():
                        decision["specific"] = (
                            decision["selective"]
                            and valid
                            and all(
                                extra[f"{metric}.{scope}.shared.pos"]["pass"]
                                for metric in ("loss", "cue")
                            )
                        )
                cells[".".join([panel, *p.FRAMES[frame][:2], letter])] = result
    count = sum(len(v[k]) for v in cells.values() for k in ("tests", "strict"))
    check(count == 8032 <= p.FAMILY, "test budget")
    return {
        "spec": plan.spec(),
        "hashes": hashes,
        "fold": fold,
        "count": count,
        "patch": patches[0],
        "frames": frames,
        "cells": cells,
    }


def main(root=p.ROOT):
    return replay(root, p, "chord", 405)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
