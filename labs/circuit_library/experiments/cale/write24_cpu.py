"""Check BF16 write reconstruction on a real layer with artificial states, on CPU."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

from experiments.cale import lab_plan, preflight
from experiments.cale import write24_gpu as gpu
from experiments.cale.causal_stats import check


def load(source):
    config = AutoConfig.from_pretrained(source, local_files_only=True).text_config
    config._experts_implementation = "eager"
    files = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config, 24)
    prefix = preflight.PREFIX + "24."
    weights = {}
    for name in layer.state_dict():
        key = prefix + name
        with safe_open(str(source / files[key]), framework="pt", device="cpu") as f:
            weights[name] = f.get_tensor(key)
    layer.load_state_dict(weights, strict=True, assign=True)
    check(all(t.device.type == "cpu" for t in layer.parameters()), "missing weights")
    return layer.eval()


@torch.inference_mode()
def exercise(source):
    layer = load(source)
    # Only the layer's executable arithmetic is tested, not a prompt or a task.
    gen = torch.Generator().manual_seed(72191)
    x = torch.randn(8, 6, 8192, generator=gen, dtype=torch.bfloat16)
    where = {"target": [0, 2], "other": [3, 5]}
    idx = torch.arange(8) ^ 1
    edit = gpu.match.transfer.replace(x, where["target"], x[idx])

    def forward(block, unused, h):
        return block(h, position_embeddings=(), attention_mask=None)

    with patch.object(gpu.st, "forward", forward):
        z = forward(layer, None, x)
        w = forward(layer, None, edit)
        raw, u = gpu.capture(layer, None, x, [0, 2, 3, 5])
        changed, v = gpu.capture(layer, None, edit, [0, 2, 3, 5])
        check(torch.equal(z, raw) and torch.equal(w, changed), "hooks changed forward")
        arms, log = gpu.assemble(raw, changed, u, v, where, x[idx][:, where["other"]])
    keep = gpu.match.transfer.replace(z, where["target"], w)
    for bg in ("live", "lock"):
        check(
            torch.equal(arms[bg + ".m0"], z) and torch.equal(arms[bg + ".m7"], keep),
            "inexact endpoints",
        )
    check(all(torch.isfinite(arm).all() for arm in arms.values()), "nonfinite")
    return {
        "purpose": "BF16 arithmetic on synthetic layer inputs only",
        "layer": 24,
        "model": preflight.REVISION,
        "shape": list(x.shape),
        "parameters": sum(v.numel() for v in layer.parameters()),
        "branches": len(arms),
        "exact_native": True,
        "exact_keep": True,
        "forward_unchanged": True,
        "max_rotation_error": max(r["error"] for r in log.values()),
        "plan": lab_plan.digest(gpu.p.PLAN),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(exercise(Path(sys.argv[1])), allow_nan=False, indent=2))
