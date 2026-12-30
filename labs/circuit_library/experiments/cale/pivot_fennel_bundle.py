"""Package the validated output columns privately. Test exact reload from this slice alone."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from experiments.cale import pivot_fennel_replay as r
from experiments.cale import preflight
from experiments.cale.causal_stats import check

IDS = [223, 140]
KEY = "39.mlp.shared_expert.down_proj.weight"


def snapshot(path, w, identity):
    check(
        not path.exists() and w.dtype == torch.bfloat16 and w.shape == (2048, 512),
        "fresh archive",
    )
    meta = {
        "key": KEY,
        "ids": json.dumps(IDS),
        "weight": r.m.digest(w),
        "model": preflight.REVISION,
        "rank": identity,
    }
    save_file({"write": w[:, IDS].cpu().contiguous()}, str(path), metadata=meta)
    return meta


def reload(path, w, meta):
    with safe_open(str(path), framework="pt", device="cpu") as box:
        check(box.metadata() == meta and box.keys() == ["write"], "component identity")
        value = box.get_tensor("write")
    check(
        value.dtype == w.dtype == torch.bfloat16
        and value.shape == (2048, 2)
        and not w[:, IDS].any(),
        "vacant positions",
    )
    w[:, IDS] = value.to(w.device)
    check(r.m.digest(w) == meta["weight"], "restored projection")


@torch.inference_mode()
def verify(packed, source, folder):
    root = r.p.ROOT
    dest = root / "pivot-565"
    rep = preflight.read(root / "pivot-fennel.json")
    check(
        rep["passing"]
        and rep["passing"][0] == 2
        and rep["rank"]["groups"][0][:2] == IDS
        and rep["spec"] == r.p.spec(),
        "tested candidate",
    )
    for name, sha in rep["hashes"].items():
        check(r.sha(root / name) == sha, "measurement hashes")
    lm, head, _ = r.port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(r.sha(idx) == rep["spec"]["index"], "index")
    weights = r.port.ferry.verify(
        lm, source, preflight.check_index(preflight.read(idx))
    )
    proj = lm.layers[39].mlp.shared_expert.down_proj
    w = proj.weight
    path = folder / "shared-223-140.safetensors"
    identity = r.sha(dest / "ranking.json")
    meta = snapshot(path, w, identity)
    check(meta["weight"] == weights["down_proj"], "original")
    checked = 0
    for j in range(3):
        screen = preflight.read(dest / f"screen-{j}.json")
        replay = preflight.read(dest / f"fennel-{j}.json")
        check(
            replay["ranking"] == identity and replay["weights"] == weights, "same model"
        )
        for i, obs in enumerate(replay["rows"]):
            first, _, states = r.unpack(
                folder / f"terminal-{j}-{i}.safetensors",
                screen["rows"][2 + i]["sealed"],
                j,
                i,
                head.weight.device,
            )
            host = states["ref"]
            orig = {
                k: r.f.raw(lm, head, r.old.mix(host, states[k]["shared"], host))
                for k in r.p.ENDS
            }
            erased = obs["sizes"]["2"][0]
            try:
                w[:, IDS] = 0
                check(not w[:, IDS].any(), "deletion")
                for k, part in (
                    ("ref", erased["ref"]),
                    ("rest", erased["U1"]["erase"]),
                    ("only", erased["R1"]["erase"]),
                ):
                    v = r.old.project(proj, states[k]["mid"])
                    y = r.f.raw(lm, head, r.old.mix(host, v, host))
                    check(
                        r.m.vocab.pack(y, first) == part["scores"][0], "deleted scores"
                    )
            finally:
                reload(path, w, meta)
            for k, y in orig.items():
                v = r.old.project(proj, states[k]["mid"])
                check(
                    v.equal(states[k]["shared"])
                    and y.equal(r.f.raw(lm, head, r.old.mix(host, v, host))),
                    "all vocabulary scores",
                )
                checked += len(y)
    check(checked == 9216, "coverage")
    print(
        json.dumps(
            {
                "columns": IDS,
                "elements": 4096,
                "bytes": path.stat().st_size,
                "checked": checked,
                "file": r.sha(path),
                "weight": meta["weight"],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("packed", "source", "folder"):
        parser.add_argument(name, type=Path)
    torch.set_float32_matmul_precision("highest")
    verify(**vars(parser.parse_args()))
