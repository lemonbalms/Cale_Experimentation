"""Check published item scores, paired contrasts and mask bytes on CPU."""

import csv
from pathlib import Path

from experiments.cale import (
    circuit_library,
    cross_audit,
    cross_domain,
    geometry,
    preflight,
)
from experiments.cale import cross_masks as masks

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"


def verify_items(path, audit):
    tasks = {r["id"]: r for r in cross_domain.questions() if r["series"] == "test"}
    groups = {
        g: [k for k, t in tasks.items() if t["split"] == g] for g in masks.DOMAINS
    }
    if (
        audit["counts"] != masks.TOTALS
        or set(audit["cases"]) != dict(masks.jobs()).keys()
    ):
        raise ValueError("different study")
    pairs = {k: {} for k in audit["cases"]}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name, rid = row.pop("condition"), row.pop("id")
            t = tasks[rid]
            if (
                rid in pairs[name]
                or row.pop("subject") != t["split"]
                or row.pop("gold") != t["gold"]
                or row.pop("question") != t["prompt"].split("?")[0] + "?"
            ):
                raise ValueError("duplicate or incorrect question")
            values = {k: int(v) for k, v in row.items() if v != ""}
            if set(values) != set(audit["cases"][name][t["split"]]):
                raise ValueError("missing or unexpected metric")
            if any(
                v < 0
                or v
                > {"generated_tokens": 512, "correct_orders": 2, "ties": 2}.get(k, 1)
                for k, v in values.items()
            ):
                raise ValueError("invalid score")
            if values["both"] != int(values["correct_orders"] == 2):
                raise ValueError("inconsistent rotation scores")
            pairs[name][rid] = values
    for name, answers in pairs.items():
        if set(answers) != set(tasks):
            raise ValueError("incomplete test set")
        for group, ids in groups.items():
            for field, total in audit["cases"][name][group].items():
                if sum(answers[i][field] for i in ids) != total:
                    raise ValueError((name, group, field))
    if cross_audit.transfers(pairs, groups) != audit["contrasts"]:
        raise ValueError("different paired outcomes")
    return sum(map(len, pairs.values()))


def verify_packed(run, cross):
    mask = run["mask"]
    size = cross["masks"][mask]["kept"]
    base = run["shared_bytes"] + run["lookup_bytes"]
    if (
        mask != "55-blend"
        or run["sha256"] != cross["masks"][mask]["sha256"]
        or run["revision"] != preflight.REVISION
        or run["reference_plan"] != cross["plan"]
        or run["kept"] != size
        or run["packed_bytes"] != size * (3 * 2048 * 2 + 4)
        or run["source_payload"] != base + 40 * 256 * 512 * 3 * 2048 * 2
        or run["payload"] != base + run["packed_bytes"]
    ):
        raise ValueError("inconsistent physical mask or payload")
    if (
        run["reference"] != cross["cases"][mask]
        or run["exact"]["cases"] != run["reference"]
    ):
        raise ValueError("different baseline")
    for name in ("choice.json", "free-0.json", "free-1.json"):
        if run["exact"]["outputs"][name] != cross["outputs"][f"{mask}/{name}"]:
            raise ValueError("packed replay digest mismatch")
    for mode in ("exact", "direct"):
        for metric in ("content", "strict", "limit", "both"):
            delta = run[mode]["changes"][metric]
            for group in masks.DOMAINS:
                change = sum(
                    k.startswith(f"test-{group}-") for k in delta["gains"]
                ) - sum(k.startswith(f"test-{group}-") for k in delta["losses"])
                if (
                    change
                    != run[mode]["cases"][group][metric]
                    - run["reference"][group][metric]
                ):
                    raise ValueError("inconsistent per-subject score")
    print(f"PASS packed payload {run['payload']:,} bytes and three reference digests")


def verify(root=EVIDENCE):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if Path(name).name != name or geometry.digest(root / name) != digest:
            raise ValueError("checksum mismatch")
    data = preflight.read(root / "cross-audit.json")
    verify_packed(preflight.read(root / "physical-audit.json"), data)
    n = verify_items(root / "cross-items.csv", data)
    archive = root / circuit_library.FILENAME
    library = circuit_library.Library(archive)
    if library.index["plan"] != data["plan"] or library.index["masks"] != data["masks"]:
        raise ValueError("incompatible study archive")
    circuit_library.verify(archive)
    for key, expected in data["overlaps"].items():
        cut, src = key.split("-", 1)
        if src.startswith("repeat-"):
            names = [f"{cut}-{part}-{src[7:]}" for part in ("a", "b")]
        else:
            names = [f"{key}-{domain}" for domain in masks.DOMAINS]
        if cross_audit.overlap(*(library.load(k) for k in names)) != expected:
            raise ValueError("different overlap")
    print(
        f"PASS {n} item rows, 79 conditions, 36 paired comparisons, 78 masks, 48 overlaps"
    )
    for key in ("baseline", "65-a-math", "65-a-capital", "65-blend", "55-blend"):
        row = data["cases"][key]
        print(key, *(row[d]["content"] for d in masks.DOMAINS))


if __name__ == "__main__":
    verify()
