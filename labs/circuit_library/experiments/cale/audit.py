"""Audit completed responses, keeping strict grading separate from presentation."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import full, protocol, report


def plain_last_line(text):
    """Strip only outer presentation. Do not search explanations for a number."""
    line = text.strip().splitlines()[-1].strip()
    for _ in range(5):
        before = line
        line = re.sub(r"^(?:final\s+)?answer\s*:\s*", "", line, flags=re.IGNORECASE)
        for left, right in (
            ("**", "**"),
            ("`", "`"),
            ("$", "$"),
            (r"\(", "\\)"),
            (r"\[", r"\]"),
            (r"\boxed{", "}"),
            (r"\text{", "}"),
        ):
            if (
                line.startswith(left)
                and line.endswith(right)
                and len(line) > len(left) + len(right)
            ):
                line = line[len(left) : -len(right)].strip()
        if line == before:
            break
    return report.normalize(line)


def scoring(path):
    strict, failed = report.grade(path)
    tasks = {r["id"]: r for r in protocol.items()}
    hits = {k: set(v) for k, v in strict.items()}
    per_group = {k: Counter() for k in hits}
    extras = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        task = tasks[key]
        group = task["split"]
        status = row["status"]
        per_group[group][status] += 1
        if (
            status == "ok"
            and row["answer"].strip()
            and key not in strict[group]
            and plain_last_line(row["answer"]) == report.normalize(task["gold"])
        ):
            hits[group].add(key)
            extras.append(key)
    return {
        "strict": {k: len(v) for k, v in strict.items()},
        "formatted": {k: len(v) for k, v in hits.items()},
        "extra": extras,
        "failed": failed,
        "status": per_group,
    }


def mask_stats(path, expected):
    with np.load(path, allow_pickle=False) as f:
        keep = f["keep"]
        if not np.array_equal(keep, expected):
            raise ValueError(f"{path}: mask does not match scores or seed")
        counts = keep.sum(axis=2)
        if not np.array_equal(counts, f["counts"]):
            raise ValueError("expert totals disagree with mask")
    return {
        **protocol.concentration(keep),
        "per_layer": counts.sum(axis=1).tolist(),
        "live_per_layer": (counts > 0).sum(axis=1).tolist(),
    }


def replay_masks(root, name):
    if name.startswith("random-"):
        seed = int(name.split("-")[1])
        return protocol.masks(np.ones(protocol.SHAPE, dtype=np.float32), seed)
    scores = np.load(root / f"{name}.npy", allow_pickle=False)
    if scores.shape != protocol.SHAPE or scores.dtype != np.float32:
        raise ValueError("unexpected score array")
    return protocol.masks(scores)


def audit(root):
    if json.loads((root / "complete.json").read_text())["evaluations"] != 1000:
        raise ValueError("run incomplete")
    manifest = json.loads((root / "run.json").read_text())
    if (
        manifest["source"] != full.fingerprint()
        or manifest["revision"] != full.REVISION
    ):
        raise ValueError("different evaluation code or checkpoint")
    traces = [json.loads(r) for r in (root / "traces.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in protocol.items() if r["split"] == "trace"]
    if [r["id"] for r in traces] != ids or any(
        not 1 <= r["tokens"] <= 512 for r in traces
    ):
        raise ValueError("invalid calibration records")
    base = root / "baseline.jsonl"
    rows = [{"case": "baseline", "cut": 0, **scoring(base)}]
    for name in dict.fromkeys(n for n, _ in full.jobs()):
        folder = root / name
        if (folder / "baseline.jsonl").read_bytes() != base.read_bytes():
            raise ValueError("different baselines")
        expected = report.table(folder)
        if expected != (folder / "report.md").read_text().strip():
            raise ValueError("strict report does not reproduce")
        for cut, keep in replay_masks(root, name):
            scores = scoring(folder / f"prune-{cut}.jsonl")
            mask = mask_stats(folder / f"prune-{cut}.npz", keep)
            rows.append({"case": name, "cut": cut, **scores, "mask": mask})
    if len(rows) != 25 or any(
        sum(sum(c.values()) for c in row["status"].values()) != 40 for row in rows
    ):
        raise ValueError("missing responses")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), ensure_ascii=False, indent=2))
