"""Cold export of a local BF16 model with physically packed routed channels."""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from experiments.cale import circuit_library, full, preflight, protocol

GRAM = preflight.PREFIX + "1.ple.ple_embedding.ngram_embedding."
FORMAT = "qwen4-kept-channels-v1"
LIB_SHA = "fbfb7881bd684c1507af04e7ba3ebc0863c255e9d40079a2c5f9e0cad9f64272"


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_experts(gate_up, down, keep):
    import torch

    if keep.ndim != 2 or keep.dtype != np.bool_:
        raise ValueError("binary expert channels required")
    count, width = keep.shape
    hidden = down.size(1)
    if (
        gate_up.shape != (count, 2 * width, hidden)
        or down.shape != (count, hidden, width)
        or gate_up.dtype != down.dtype
        or down.dtype != torch.bfloat16
    ):
        raise ValueError("wrong shape or dtype")
    ids = torch.from_numpy(np.flatnonzero(keep).astype(np.int64))
    experts, channels = ids // width, ids % width
    return {
        "index": ids.to(torch.int32),
        "gate": gate_up[experts, channels],
        "up": gate_up[experts, width + channels],
        "down": down.transpose(1, 2)[experts, channels],
    }


def check_packed(weights, keep, gate_up=None, down=None):
    import torch

    if set(weights) != {"index", "gate", "up", "down"}:
        raise ValueError("unexpected expert tensor keys")
    ids = weights["index"]
    if ids.dtype != torch.int32 or not np.array_equal(
        ids.numpy(), np.flatnonzero(keep)
    ):
        raise ValueError("retained channels changed")
    e, i = ids.long() // keep.shape[1], ids.long() % keep.shape[1]
    for name in ("gate", "up", "down"):
        value = weights[name]
        if (
            value.dtype != torch.bfloat16
            or value.ndim != 2
            or value.size(0) != len(ids)
        ):
            raise ValueError("incorrect compact layout")
        if gate_up is not None:
            ref = (
                down.transpose(1, 2)[e, i]
                if name == "down"
                else gate_up[e, i + (keep.shape[1] if name == "up" else 0)]
            )
            if not torch.equal(ref.view(torch.int16), value.view(torch.int16)):
                raise ValueError("lossy export")


def lookup_parts(mapping):
    names = [GRAM + f"shard_{i}.weight" for i in range(128)]
    if set(names) != {k for k in mapping if k.startswith(GRAM)}:
        raise ValueError("unexpected n-gram table")
    return names


def tensor(path, mapping, name):
    from safetensors import safe_open

    with safe_open(path / mapping[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def write_lookup(path, mapping, names, target):
    """Stream 128 consecutive parts into one CPU-mappable BF16 tensor."""
    import torch

    rows, cols = 1250028, 128
    total = rows * cols * len(names) * 2
    header = json.dumps(
        {
            "table": {
                "dtype": "BF16",
                "shape": [rows * len(names), cols],
                "data_offsets": [0, total],
            }
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    h = hashlib.sha256()
    with target.open("xb") as f:
        f.write(len(header).to_bytes(8, "little"))
        f.write(header)
        for key in names:
            t = tensor(path, mapping, key)
            if t.shape != (rows, cols) or t.dtype != torch.bfloat16:
                raise ValueError("bad table part")
            data = memoryview(t.view(torch.uint8).numpy()).cast("B")
            h.update(data)
            if f.write(data) != len(data):
                raise OSError("incomplete table")
            del t, data
    with target.open("rb") as f:
        f.seek(len(header) + 8)
        if hashlib.file_digest(f, "sha256").digest() != h.digest():
            raise ValueError("n-gram readback failed")
    return total


def export(source, archive, key, output):
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    t0 = time.monotonic()
    index = preflight.read(source / "model.safetensors.index.json")
    mapping = preflight.check_index(index)
    if digest(archive) != LIB_SHA:
        raise ValueError("different mask library")
    lib = circuit_library.Library(archive)
    keep = lib.load(key)
    base_bytes = int(index["metadata"]["total_size"])
    if int(shutil.disk_usage(output.parent).free) < base_bytes:
        raise RuntimeError("insufficient storage")
    output.mkdir(mode=0o700)
    meta = {
        "format": FORMAT,
        "revision": preflight.REVISION,
        "mask": key,
        "sha256": lib.index["masks"][key]["sha256"],
        "plan": lib.index["plan"],
        "source_payload": base_bytes,
        "files": {},
        "common": [],
        "experts": [],
    }

    def record(file):
        meta["files"][str(file.relative_to(output))] = digest(file)

    for name in ("config.json", "generation_config.json", "LICENSE"):
        shutil.copyfile(source / name, output / name)
        record(output / name)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "merges.txt",
        "vocab.json",
    ):
        d = output / "tokenizer-compat"
        d.mkdir(exist_ok=True)
        shutil.copyfile(source / d.name / name, d / name)
        record(d / name)
    skip = set(lookup_parts(mapping))
    for l in range(protocol.SHAPE[0]):
        gate, down = [preflight.expert_key(l, n) for n in ("gate_up_proj", "down_proj")]
        skip.update((gate, down))
    common = 0
    for i, shard in enumerate(sorted(set(mapping.values()))):
        with safe_open(source / shard, framework="pt", device="cpu") as f:
            keys = f.keys()
            if set(keys) != {k for k, v in mapping.items() if v == shard}:
                raise ValueError("different source index")
            items = {k: f.get_tensor(k) for k in keys if k not in skip}
            if not items:
                continue
            target = output / f"shared-{i:02d}.safetensors"
            save_file(items, target)
            common += sum(x.nbytes for x in items.values())
            record(target)
            meta["common"].append(target.name)
            del items
    print("shared bytes", common, flush=True)
    routed = 0
    for l, layer in enumerate(keep):
        a, b = [
            tensor(source, mapping, preflight.expert_key(l, n))
            for n in ("gate_up_proj", "down_proj")
        ]
        weights = pack_experts(a, b, layer)
        file = output / f"experts-{l:02d}.safetensors"
        save_file(weights, file)
        routed += sum(v.nbytes for v in weights.values())
        del weights
        check_packed(load_file(file), layer, a, b)
        del a, b
        meta["experts"].append(file.name)
        record(file)
        print(
            "layer",
            l,
            "kept",
            int(layer.sum()),
            "elapsed",
            round(time.monotonic() - t0, 1),
            flush=True,
        )
    table = output / "lookup.safetensors"
    lookup = write_lookup(source, mapping, lookup_parts(mapping), table)
    record(table)
    if common + lookup + keep.size * 3 * 2048 * 2 != base_bytes or routed != int(
        keep.sum()
    ) * (3 * 2048 * 2 + 4):
        raise ValueError("unaccounted bytes")
    meta.update(
        shared_bytes=common,
        lookup_bytes=lookup,
        packed_bytes=routed,
        kept=int(keep.sum()),
        payload=common + lookup + routed,
        elapsed_s=time.monotonic() - t0,
    )
    full.dump(output / "packed.json", meta)
    print(
        "PASS packed", key, meta["payload"], "bytes", round(meta["elapsed_s"], 2), "s"
    )


def verify(path):
    meta = preflight.read(path / "packed.json")
    if meta["format"] != FORMAT or meta["revision"] != preflight.REVISION:
        raise ValueError("unsupported snapshot")
    for name, want in meta["files"].items():
        file = path / name
        if not file.resolve().is_relative_to(path.resolve()) or digest(file) != want:
            raise ValueError("file integrity error")
    print("PASS verified", len(meta["files"]), "files")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--mask", choices=["55-blend", "65-blend"], default="55-blend")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
    elif not args.source or not args.library:
        parser.error("provide --source and --library")
    else:
        export(args.source, args.library, args.mask, args.output)
