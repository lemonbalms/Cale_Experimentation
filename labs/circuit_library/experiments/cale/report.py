"""Produce a paired scorecard from completed model runs. Never infer missing answers."""

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

from experiments.cale.protocol import CUTS, SHAPE, concentration, items


def normalize(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in folded if not unicodedata.combining(c)).strip()


def grade(path):
    data = {row["id"]: row for row in items() if row["split"] != "trace"}
    hits = {"math": set(), "capital": set()}
    failed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        expected = data.pop(row["id"], None)
        if expected is None:
            raise ValueError(f"{path}: unknown or duplicate ID {row['id']}")
        if row["status"] not in {"ok", "limit", "loop", "empty"}:
            raise ValueError(f"{path}: incomplete run")
        if row["status"] != "ok" or not row["answer"].strip():
            failed += 1
        elif normalize(row["answer"].strip().splitlines()[-1]) == normalize(
            expected["gold"]
        ):
            hits[expected["split"]].add(row["id"])
    if data:
        raise ValueError(f"{path}: missing {len(data)} examples")
    return hits, failed


def table(folder):
    baseline, failures = grade(folder / "baseline.jsonl")
    previous = np.ones(SHAPE, dtype=bool)
    lines = [
        "| 제거율 | 산술 /20 | 수도 /20 | 산술 유지 | 수도 정답 유실 | 생성 실패 | 잔존 채널 | 전문가 쌍 | HHI | 상위 1% 비중 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cut in (0, *CUTS):
        if cut:
            scores, failures = grade(folder / f"prune-{cut}.jsonl")
            with np.load(folder / f"prune-{cut}.npz", allow_pickle=False) as file:
                keep = file["keep"]
            if (
                keep.shape != SHAPE
                or keep.dtype != bool
                or keep.sum() != round(keep.size * (100 - cut) / 100)
                or np.any(keep & ~previous)
            ):
                raise ValueError(f"invalid mask at {cut}%")
            previous = keep
        else:
            scores = baseline
        stats = concentration(previous)
        retained = len(baseline["math"] & scores["math"])
        lost = len(baseline["capital"] - scores["capital"])
        retention = f"{retained}/{len(baseline['math'])}" if baseline["math"] else "—"
        loss = f"{lost}/{len(baseline['capital'])}" if baseline["capital"] else "—"
        lines.append(
            f"| {cut}% | {len(scores['math'])} | {len(scores['capital'])} | "
            f"{retention} | {loss} | {failures} | {stats['kept']:,} | "
            f"{stats['live_expert_pairs']:,} | {stats['hhi']:.7f} | "
            f"{stats['top_1pct_share']:.2%} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(table(parser.parse_args().folder))
