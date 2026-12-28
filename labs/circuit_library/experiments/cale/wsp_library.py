"""Portable overlays with membership lookup and independent, weight-free verification."""

import argparse
import hashlib
import math
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiments.cale import (
    circuit_library,
    cross_masks,
    preflight,
    protocol,
    wsp_audit,
    wsp_report,
)

ARCHIVE = "wsp-masks.zip"


def check_name(name):
    if not re.fullmatch(r"(?:math|capital|sort|blend)-[0-9]{2}|shuffle", name):
        raise ValueError("invalid overlay name")
    return name + ".bits"


def export(root, folder):
    info = preflight.read(folder / "wsp-audit.json")
    with ZipFile(folder / ARCHIVE, "x", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for label, item in info["library"].items():
            name = check_name(label)
            raw = (root / "library" / name).read_bytes()
            if (
                len(raw) != math.prod(protocol.SHAPE) // 8
                or hashlib.sha256(raw).hexdigest() != item["sha"]
            ):
                raise ValueError("invalid library entry")
            z.writestr(name, raw)


def load(folder):
    info = preflight.read(folder / "wsp-audit.json")
    parent = circuit_library.Library(folder / circuit_library.FILENAME).load("55-blend")
    entries = info["library"]
    masks = {}
    with ZipFile(folder / ARCHIVE) as z:
        if sorted(z.namelist()) != sorted(check_name(k) for k in entries):
            raise ValueError("unexpected contents")
        for key, item in entries.items():
            name = check_name(key)
            if z.getinfo(name).file_size != parent.size // 8:
                raise ValueError("wrong dimensions")
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != item["sha"]:
                raise ValueError("invalid digest")
            mask = cross_masks.unpack(raw, protocol.SHAPE)
            if np.any(mask & ~parent) or int(mask.sum()) != item["kept"]:
                raise ValueError("not a subset of the packed checkpoint")
            if key != "shuffle" and int(mask.sum()) != round(
                int(parent.sum()) * int(key.split("-")[1]) / 100
            ):
                raise ValueError("wrong overlay size")
            masks[key] = mask
    selected = info["policy"]
    blend = selected["blend"]
    if blend and masks["shuffle"].sum() != masks[blend].sum():
        raise ValueError("unmatched control")
    for group, key in selected["specialists"].items():
        expected = info["composition"][group]
        if int(masks[key].sum()) != expected["kept"] or (
            blend
            and int((masks[key] & masks[blend]).sum()) != expected["included_in_blend"]
        ):
            raise ValueError("inconsistent overlap")
    return masks


def verify_cue(folder, base):
    results = preflight.read(folder / "wsp-cue.json")
    rows = preflight.read(folder / "wsp-cue-items.json")
    for phase in ("guard", "regression"):
        if set(rows[phase]) != set(results["results"]):
            raise ValueError("missing cue condition")
        wsp_report.check_rows({"base": base[phase]["base"], **rows[phase]})
    for name, result in results["results"].items():
        for phase in ("guard", "regression"):
            measurement = wsp_report.measurements(
                rows[phase][name], base[phase]["base"], result[phase]["seconds"]
            )
            if measurement != result[phase]:
                raise ValueError("cue scores changed")
        targets = wsp_report.targets(
            rows["regression"][name], result["regression"]["seconds"]
        )
        if targets != result["targets"] or result["passed"] != (
            all(targets.values())
            and all(result[k]["passed"] for k in ("guard", "regression"))
        ):
            raise ValueError("incorrect cue decision")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--export-from", type=Path)
    p.add_argument("--find", type=int, nargs=3, metavar=("LAYER", "EXPERT", "CHANNEL"))
    args = p.parse_args()
    if args.export_from:
        export(args.export_from, args.folder)
    folder = args.folder
    detail = preflight.read(folder / "wsp-audit.json")
    items = preflight.read(folder / "wsp-items.json")
    wsp_audit.verify(detail, items)
    verify_cue(folder, items)
    masks = load(folder)
    for key, mask in masks.items():
        if args.find:
            if not all(
                0 <= i < n for i, n in zip(args.find, protocol.SHAPE, strict=True)
            ):
                raise ValueError("outside model")
            if not mask[tuple(args.find)]:
                continue
        print(key, int(mask.sum()), detail["library"][key]["sha"][:12])
    print("PASS", len(masks), "masks, main and follow-up item scores")


if __name__ == "__main__":
    main()
