"""Portable data-only library of masks for the pinned Qwen4 BF16 revision."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cale import cross_masks as masks
from experiments.cale import geometry, preflight, protocol

FILENAME = "qwen4-cross-masks.zip"


def keys():
    return [name for name, _ in masks.jobs() if name != "baseline"]


def pack(folder, target):
    """Use only the frozen mask data, without weights or any model responses."""
    plan = preflight.read(folder / "plan.json")
    if plan["revision"] != preflight.REVISION:
        raise ValueError("unexpected model")
    lib = preflight.read(folder / "library.json")
    if set(keys()) != set(lib["masks"]):
        raise ValueError("missing condition")
    meta = {
        "revision": preflight.REVISION,
        "model": preflight.MODEL,
        "plan": geometry.digest(folder / "plan.json"),
        "shape": list(protocol.SHAPE),
        "bitorder": "little",
        "layout": "layer,expert,channel",
        "one": "keep",
        "masks": lib["masks"],
    }
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=5) as out:
        out.writestr("index.json", json.dumps(meta, indent=2))
        for key in keys():
            keep = masks.read_mask(folder, key, meta["masks"][key])
            out.writestr("masks/" + key + ".bits", masks.packed(keep))
    verify(target, folder)


class Library:
    """Read by explicit task and cut. The caller controls the private model."""

    def __init__(self, path):
        self.path = Path(path)
        with ZipFile(self.path) as z:
            names = z.namelist()
            expected = {"index.json"} | {"masks/" + key + ".bits" for key in keys()}
            if (
                len(names) != len(expected)
                or set(names) != expected
                or z.getinfo("index.json").file_size > 1024**2
            ):
                raise ValueError("different archive contents")
            self.index = json.loads(z.read("index.json"))
        if (
            self.index["model"] != preflight.MODEL
            or self.index["revision"] != preflight.REVISION
            or self.index["shape"] != list(protocol.SHAPE)
            or self.index["bitorder"] != "little"
            or self.index["layout"] != "layer,expert,channel"
            or self.index["one"] != "keep"
            or set(self.index["masks"]) != set(keys())
        ):
            raise ValueError("incompatible library")

    def load(self, key):
        import math

        meta = self.index["masks"][key]
        name = "masks/" + key + ".bits"
        with ZipFile(self.path) as z:
            if z.getinfo(name).file_size != (math.prod(protocol.SHAPE) + 7) // 8:
                raise ValueError("different mask dimensions")
            data = z.read(name)
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError("mask digest mismatch")
        keep = masks.unpack(data, protocol.SHAPE)
        cut = int(key.split("-")[0])
        if int(keep.sum()) != meta["kept"] or meta["kept"] != round(
            keep.size * (100 - cut) / 100
        ):
            raise ValueError("wrong mask budget")
        return keep


def verify(target, folder=None):
    lib = Library(target)
    if folder is not None and (
        lib.index["plan"] != geometry.digest(folder / "plan.json")
        or lib.index["masks"] != preflight.read(folder / "library.json")["masks"]
    ):
        raise ValueError("archive is for a different evaluation")
    for key in keys():
        lib.load(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--from-results", type=Path)
    args = parser.parse_args()
    if args.from_results:
        pack(args.from_results, args.archive)
    else:
        verify(args.archive)
    print(
        "PASS",
        len(keys()),
        "masks",
        args.archive.stat().st_size,
        "bytes",
        geometry.digest(args.archive),
    )
