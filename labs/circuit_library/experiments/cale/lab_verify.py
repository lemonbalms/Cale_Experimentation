"""Pair independently loaded outputs, validate provenance and export numeric evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiments.cale import (
    cross_masks,
    full,
    lab_adapt,
    lab_export,
    preflight,
    protocol,
)
from experiments.cale import lab_plan as plan
from experiments.cale import lab_report as report


def check_read(root, name="open.log"):
    lines = (root / name).read_text().splitlines()
    if not any("experts-39.safetensors" in s for s in lines):
        raise ValueError("missing open evidence")
    if any(
        k in s
        for k in (
            "physical-5/",
            "cross-domain-4/",
            "models/Qwen4-35B-A3B",
            "/experiments/cale/",
            "/recipient-adapter/",
            "/wsp-6b/",
        )
        for s in lines
    ):
        raise ValueError("unexpected original dependency")
    return True


def grade_free(rows):
    by_id = {r["id"]: r for r in rows}
    if len(rows) != 10 or len(by_id) != 10:
        raise ValueError("need 10 free probes")
    out = []
    for i, (domain, _, gold) in enumerate(lab_export.PROBES):
        r = by_id[f"probe-{i:02}"]
        out.append(
            {
                "task": domain,
                "correct": r["answer"].strip().casefold() == gold.casefold(),
                "domain": r["domain"],
                "mask": r["mask"],
            }
        )
    return out


def packed_predictions(records, rows):
    return {
        k: "".join(plan.LETTERS[v[r["id"]]] for r in rows) for k, v in records.items()
    }


def unpack_predictions(packed, rows):
    if any(len(s) != len(rows) or set(s) - set(plan.LETTERS) for s in packed.values()):
        raise ValueError("invalid answer labels")
    return {
        k: {r["id"]: plan.LETTERS.index(v) for r, v in zip(rows, s, strict=True)}
        for k, s in packed.items()
    }


def reader(root, dataset, test, config, summary, predictions, *, split):
    payload = preflight.read(
        root / ("standalone-results.json" if split else "aligned-results.json")
    )
    by_id = {r["id"]: r for r in payload["outputs"]}
    expected = lab_export.challenge(dataset)
    if (
        len(by_id) != len(expected)
        or len(payload["outputs"]) != len(expected)
        or set(by_id) != {x["id"] for x in expected}
    ):
        raise ValueError("incomplete deployment")
    actual = {}
    for r in test:
        key = r["id"]
        gold_domain = config["routes"][key]
        o = by_id[key]
        if (o["domain"], o["mask"]) != (
            gold_domain,
            summary["policy"].get(gold_domain, "packed"),
        ):
            raise ValueError("routing mismatch")
        if type(o["answer"]) != int or not 0 <= o["answer"] < 4:
            raise ValueError("not a choice")
        actual[key] = o["answer"]
    parity = preflight.read(root / ("parity.json" if split else "aligned-parity.json"))
    if split:
        predictions["same_static"] = parity["all"]
    predictions["split_batches" if split else "same_batches"] = parity["routed"]
    predictions["split" if split else "standalone"] = actual
    free = grade_free([o for o in payload["outputs"] if o["id"].startswith("probe-")])
    single = preflight.read(
        root / ("single-results.json" if split else "aligned-single.json")
    )
    if (
        len(single["outputs"]) != 5
        or len({r["id"] for r in single["outputs"]}) != 5
        or len(single["peak_gib"]) != 1
        or len(payload["peak_gib"]) != 3
    ):
        raise ValueError("check stream reader")
    if single["outputs"] != parity["sample"]:
        raise ValueError("one-device drift on identical batch")
    return {
        "isolated": check_read(root, "open.log" if split else "aligned-open.log"),
        "same_sample_matches": len(single["outputs"]),
        "different_batch_matches": sum(
            by_id[row["id"]] == row for row in single["outputs"]
        ),
        "free": free,
        "free_correct": sum(r["correct"] for r in free),
        "agreement": sum(actual[k] == predictions["gated_table"][k] for k in actual),
        "stream": {k: single[k] for k in ("load_seconds", "seconds", "peak_gib")}
        | {"n": len(single["outputs"])},
        "resident": {k: payload[k] for k in ("load_seconds", "seconds", "peak_gib")},
    }


def evidence(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    config, masks = lab_adapt.verify(root)
    dataset = plan.check(root)
    test = [r for r in dataset if r["panel"] == "test"]
    summary = preflight.read(root / "review.json")
    predictions = preflight.read(root / "predictions.json")
    if report.report(test, predictions) != summary["scores"]:
        raise ValueError("main scores differ")
    release = preflight.read(root / "standalone/manifest.json")
    summary["split_control"] = reader(
        root, dataset, test, config, summary, predictions, split=True
    )
    summary["portable"] = reader(
        root, dataset, test, config, summary, predictions, split=False
    )
    summary["portable"].update(
        {k: release[k] for k in ("format", "bytes", "expert_bytes", "lookup_bytes")}
    )
    predictions["fused_static"] = preflight.read(root / "fusion.json")
    summary["portable"]["manifest"] = plan.digest(release)
    summary["portable"]["reader_agreements"] = agreements(predictions)
    for a, b in PAIRS + (
        ("original", "rand_task"),
        ("packed", "rand_task"),
        ("rand_task", "math"),
        ("packed", "standalone"),
        ("original", "standalone"),
        ("fused_static", "same_batches"),
        ("same_static", "split_batches"),
    ):
        summary["comparisons"][b + "-vs-" + a] = report.compare(
            test, predictions[a], predictions[b]
        )
    summary["scores"] = report.report(test, predictions)
    summary["sources"] = config["recipient"]
    summary["dev"] = preflight.read(root / "policy.json")["dev"]
    summary["maps"] = {}
    with ZipFile(dest / "library-masks.zip", "w", compression=ZIP_DEFLATED) as z:
        for k, m in sorted(masks.items()):
            data = cross_masks.packed(m)
            z.writestr(k + ".bits", data)
            summary["maps"][k] = {
                "sha": hashlib.sha256(data).hexdigest(),
                "kept": int(m.sum()),
            }
    full.dump(dest / "library-report.json", summary)
    full.dump(dest / "library-choices.json", packed_predictions(predictions, test))
    verify(dest)


PAIRS = (
    ("gated_table", "standalone"),
    ("mixed_table", "same_static"),
    ("mixed_table", "fused_static"),
    ("same_static", "fused_static"),
    ("gated_table", "same_batches"),
    ("same_batches", "standalone"),
    ("gated_table", "split"),
    ("gated_table", "split_batches"),
    ("split_batches", "split"),
    ("split_batches", "same_batches"),
    ("split", "standalone"),
)


def agreements(scores):
    return {
        b + "-vs-" + a: sum(scores[a][k] == scores[b][k] for k in scores[a])
        for a, b in PAIRS
    }


def verify(path):
    summary = preflight.read(path / "library-report.json")
    rows = [r for r in plan.generate() if r["panel"] == "test"]
    if summary["revision"] != preflight.REVISION or plan.digest(
        summary["rules"]
    ) != plan.digest(plan.RULES):
        raise ValueError("not the same study")
    out = unpack_predictions(preflight.read(path / "library-choices.json"), rows)
    if agreements(out) != summary["portable"]["reader_agreements"]:
        raise ValueError("reader comparison changed")
    for reader_name, variant in (
        ("portable", "standalone"),
        ("split_control", "split"),
    ):
        result = summary[reader_name]
        if (
            not result["isolated"]
            or result["same_sample_matches"] != 5
            or len(result["free"]) != 10
            or result["free_correct"] != sum(r["correct"] for r in result["free"])
            or result["agreement"] != agreements(out)[variant + "-vs-gated_table"]
        ):
            raise ValueError("incorrect reader record")
    if report.report(rows, out) != summary["scores"]:
        raise ValueError("incorrect score")
    for key, item in summary["comparisons"].items():
        b, a = key.split("-vs-")
        sub = rows
        if b.endswith("-only") or b == "math-transfer":
            sub = [r for r in rows if r["group"] == b.split("-")[0]]
            b = "transplant" if b == "math-transfer" else b.removesuffix("-only")
        if item != report.compare(sub, out[a], out[b]):
            raise ValueError("inconsistent comparison " + key)
    with ZipFile(path / "library-masks.zip") as z:
        if sorted(z.namelist()) != sorted(k + ".bits" for k in summary["maps"]):
            raise ValueError("unexpected files")
        masks = {}
        for k, v in summary["maps"].items():
            f = z.getinfo(k + ".bits")
            if f.file_size != 655360:
                raise ValueError("bad mask size")
            data = z.read(f)
            masks[k] = cross_masks.unpack(data, protocol.SHAPE)
            if (
                hashlib.sha256(data).hexdigest() != v["sha"]
                or masks[k].sum() != v["kept"]
            ):
                raise ValueError("wrong mask")
    core = masks["math"] & masks["capital"] & masks["sort"]
    if not np.array_equal(core, masks["core"]) or not np.array_equal(
        masks["no_core"], masks["packed"] & ~core
    ):
        raise ValueError("core mismatch")
    for g in plan.DOMAINS:
        m = masks[g]
        control = masks["random-" + g]
        if (
            np.any(core & ~m)
            or np.any((control | m) & ~masks["packed"])
            or np.any(core & ~control)
            or not np.array_equal(m.sum(-1), control.sum(-1))
        ):
            raise ValueError("unequal mask budget")
    for a, b in (("math", "rand_task"), ("core", "rand_core")):
        if not np.array_equal(masks[a].sum(-1), masks[b].sum(-1)):
            raise ValueError("unmatched control")
    print(
        "PASS",
        len(rows),
        "test items",
        len(out),
        "conditions",
        len(masks),
        "masks",
        flush=True,
    )
    print(json.dumps(summary["portable"], ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--study", type=Path)
    a = p.parse_args()
    if a.study:
        evidence(a.study, a.dest)
    else:
        verify(a.dest)
