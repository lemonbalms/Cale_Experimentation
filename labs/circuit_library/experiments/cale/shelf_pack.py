"""254. Build reloadable, model-bound components from previous frozen selections.

Keep all parameter tensors private on the checkpoint host. Only the manifest
and behavioral records leave it. A package is a candidate, not a working skill.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, lab_plan, pack_model, preflight, readmap_gpu
from experiments.cale import locus_plan as loc
from experiments.cale.causal_stats import check

EXPERTS = ("math", "code", "intent")
PLAN = "c79be07a801e5ec5a008f662853e1a376299432dc9a9ad64d8badbc6dd0bb8e2"
PAIRS = "91e91eefed8382789606ce4d2550743b94c3876700d49e754a247834e5ee6d38"
SCHEMA = "qwen4.cale.shelf.v1"
WIDTH = 512


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection(root):
    folder = root / "specificity-3"
    check(
        digest(folder / "plan.json") == PLAN and digest(folder / "pairs.npz") == PAIRS,
        "wrong mask bank",
    )
    chosen = {}
    with np.load(folder / "pairs.npz", allow_pickle=False) as data:
        parent = np.unpackbits(data["parent"], axis=-1).ravel()
        for g in EXPERTS:
            indices = data[g + "_links"]
            activity = data[g + "_rms"].astype(float)
            original = np.unpackbits(data[g], axis=-1).ravel()
            a, b = indices.T
            check(
                len(known := np.unique(indices)) == indices.size
                and known.min() >= 0
                and known.max() < 40 * 256 * WIDTH,
                "duplicate or invalid address",
            )
            check(
                np.all(a // WIDTH == b // WIDTH)
                and np.all(parent[a] == parent[b])
                and np.all(original[a])
                and not original[b].any(),
                "invalid match",
            )
            check(
                np.isfinite(activity).all()
                and activity.min() > 0
                and np.max(activity.max(1) / activity.min(1)) <= 1.05,
                "activity",
            )
            chosen[g] = indices
    return chosen


def locate(ids, width):
    return ids // width, ids % width


def extract(gu, down, bank):
    width = down.shape[-1]
    check(
        gu.shape == (len(down), 2 * width, down.shape[1])
        and gu.dtype == down.dtype == torch.bfloat16,
        "expert shape",
    )
    e, n = locate(bank, width)
    return {
        "index": bank.clone(),
        "gate": gu[e, n].clone(),
        "up": gu[e, n + width].clone(),
        "down": down[e, :, n].clone(),
    }


def apply(gu, down, package, *, erase):
    width = down.shape[-1]
    e, n = locate(package["index"], width)
    gu[e, n] = 0 if erase else package["gate"]
    gu[e, n + width] = 0 if erase else package["up"]
    down[e, :, n] = 0 if erase else package["down"]


def exact(gu, down, part):
    return all(
        torch.equal(x.view(torch.int16), part[k].view(torch.int16))
        for k, x in extract(gu, down, part["index"]).items()
        if k != "index"
    )


def put(folder, key, part):
    path = folder / (key + ".safetensors")
    check(not path.exists(), "duplicate package")
    save_file({k: v.contiguous() for k, v in part.items()}, path)
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def get(folder, manifest, key):
    path = folder / (key + ".safetensors")
    check(
        manifest["schema"] == SCHEMA
        and manifest["revision"] == preflight.REVISION
        and digest(path) == manifest["files"][key]["sha256"],
        "incompatible package",
    )
    return load_file(path)


def toggle(w, patch):
    check(
        w.dtype == torch.bfloat16
        and patch.dtype == torch.int16
        and patch.shape == w.shape,
        "patch shape",
    )
    return (w.contiguous().view(torch.int16) ^ patch).view(torch.bfloat16)


@torch.inference_mode()
def build(root, source, folder):
    chosen = selection(root)
    manifest = {
        "schema": SCHEMA,
        "revision": preflight.REVISION,
        "origin": PAIRS,
        "fit": loc.FIT,
        "components": {g: len(ix) for g, ix in chosen.items()},
        "overlap": {},
        "files": {},
        "v": {},
    }
    for g, h in itertools.combinations(EXPERTS, 2):
        manifest["overlap"][g + "+" + h] = len(
            np.intersect1d(chosen[g][:, 0], chosen[h][:, 0])
        )
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    spaces, fit = readmap_gpu.calibrated(root)
    check(fit == loc.FIT, "readout fit")
    old = loc.previous()["basis"]
    folder.mkdir()
    for i in range(40):
        gu, down = [
            pack_model.tensor(source, index, preflight.expert_key(i, k))
            for k in ("gate_up_proj", "down_proj")
        ]
        check(len(gu) == 256 and down.shape[-1] == WIDTH, "model")
        for g, ix in chosen.items():
            for j, kind in enumerate(("candidate", "control")):
                column = ix[:, j]
                bank = torch.from_numpy(
                    column[column // (256 * WIDTH) == i] % (256 * WIDTH)
                )
                key = f"{g}.{kind}.{i}"
                manifest["files"][key] = put(folder, key, extract(gu, down, bank))
                check(exact(gu, down, get(folder, manifest, key)), "expert package")
        del gu, down
        if i in loc.SITES:
            w = pack_model.tensor(
                source, index, f"{preflight.PREFIX}{i}.self_attn.v_proj.weight"
            )
            linear = torch.nn.Linear(
                w.shape[1], w.shape[0], bias=False, device="meta", dtype=w.dtype
            )
            linear.weight = torch.nn.Parameter(w, requires_grad=False)
            copies, info = readmap_gpu.prepare(linear, spaces[i])
            check(
                info["patch"] == old[str(i)]["patch"]
                and info["weight"] == old[str(i)]["weight"],
                "readout copy",
            )
            part = {
                k: w.view(torch.int16) ^ copies[k].weight.view(torch.int16)
                for k in ("erase", "sham1", "sham2")
            }
            key = f"readout.{i}"
            manifest["files"][key] = put(folder, key, part)
            restored = get(folder, manifest, key)
            check(
                all(
                    readmap_gpu.fingerprint(toggle(toggle(w, v), v)) == info["weight"]
                    for v in restored.values()
                ),
                "patch undo",
            )
            manifest["v"][str(i)] = info["weight"]
    manifest["bytes"] = sum(r["bytes"] for r in manifest["files"].values())
    full.atomic(
        folder / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(
        lab_plan.digest(manifest),
        manifest["components"],
        manifest["overlap"],
        manifest["bytes"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "folder"):
        cli.add_argument(key, type=Path)
    torch.set_num_threads(2)
    build(**vars(cli.parse_args()))
