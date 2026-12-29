"""Stage 17. Replay the earlier 1,100-row layout including the 100 development items."""

import argparse
import os
from pathlib import Path

from experiments.cale import lab_plan, replication


def contract(old, new):
    rows = [r for r in lab_plan.check(old) if r["panel"] != "practice"]
    _, masks, trial = replication.load(new)
    if trial != replication.TRIAL or len(rows) != 1100:
        raise ValueError("different trial")
    before = lab_plan.masks(old)
    for name, previous in [
        ("packed", "packed"),
        ("math", "math"),
        ("previous", "rand_task"),
    ]:
        if not (masks[name] == before[previous]).all():
            raise ValueError("controls changed")
    signature = lab_plan.digest([trial, rows, replication.NAMES, lab_plan.RULES])
    return rows, masks, signature


if __name__ == "__main__":
    from experiments.cale.replication_gpu import score

    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "new", "packed", "source"):
        p.add_argument(k, type=Path)
    p.add_argument("shard", type=int, choices=range(3))
    a = p.parse_args()
    rows, masks, signature = contract(a.old, a.new)
    score(
        a.root,
        a.packed,
        a.source,
        a.shard,
        rows,
        masks,
        signature,
        replication.NAMES,
        state_gib=20,
    )
