"""Read-only offline Qwen4 checks. No generation or full checkpoint materialization."""

import argparse
import json
import math
from pathlib import Path

from experiments.cale.protocol import SHAPE, TraceMeter, items

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MODEL = "Qwen/Qwen4-35B-A3B"
TOTAL = 113675734170
PREFIX = "model.language_model.layers."
EFFORT = "low"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expert_key(layer, name):
    return f"{PREFIX}{layer}.mlp.experts.{name}"


def check_index(index):
    mapping = index["weight_map"]
    if len(mapping) != 1466 or len(set(mapping.values())) != 33:
        raise ValueError("unexpected tensor or shard count")
    for layer in range(SHAPE[0]):
        for projection in ("gate_up_proj", "down_proj"):
            if expert_key(layer, projection) not in mapping:
                raise ValueError(f"missing expert projection in layer {layer}")
    if any(Path(name).name != name for name in mapping.values()):
        raise ValueError("invalid shard name")
    return mapping


def verify_files(root, model_dir, index):
    from safetensors import safe_open

    manifest = read(root / "manifest.json")
    if manifest["id"] != MODEL or manifest["sha"] != REVISION:
        raise ValueError("unexpected model revision")
    evidence = read(root / "logs/verified.json")
    if (evidence["revision"], evidence["files"], evidence["bytes"]) != (
        REVISION,
        55,
        TOTAL,
    ):
        raise ValueError("download verification record is incomplete")
    entries = manifest["siblings"]
    if len(entries) != 55 or sum(e["size"] for e in entries) != TOTAL:
        raise ValueError("incorrect manifest size")
    for entry in entries:
        path = model_dir / entry["rfilename"]
        if not path.resolve().is_relative_to(model_dir.resolve()):
            raise ValueError("file outside snapshot")
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"incomplete file {path.name}")
    mapping = check_index(index)
    payload = 0
    for name in sorted(set(mapping.values())):
        path = model_dir / name
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
        payload += path.stat().st_size - 8 - length
        with safe_open(str(path), framework="pt", device="cpu") as f:
            keys = {k for k, v in mapping.items() if v == name}
            if set(f.keys()) != keys:
                raise ValueError(f"index disagrees with {name}")
            for key in keys:
                if key.startswith(PREFIX) and ".mlp.experts." in key:
                    tensor = f.get_slice(key)
                    expected = (
                        [256, 1024, 2048]
                        if key.endswith("gate_up_proj")
                        else [256, 2048, 512]
                    )
                    if tensor.get_shape() != expected or tensor.get_dtype() != "BF16":
                        raise ValueError(f"unexpected expert tensor {key}")
    if payload != index["metadata"]["total_size"]:
        raise ValueError("incorrect tensor payload size")
    print("PASS 55 files, 33 shards, 1466 tensors, payload bytes", payload)


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=EFFORT,
        return_dict=False,
    )


def check_tokenizer(model_dir):
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    text = config.text_config
    if (text.num_hidden_layers, text.num_experts, text.moe_intermediate_size) != SHAPE:
        raise ValueError("unexpected MoE dimensions")
    if text.num_experts_per_tok != 8 or text.hidden_size != 2048:
        raise ValueError("unexpected top-k or hidden size")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer-compat", local_files_only=True, trust_remote_code=False
    )
    lengths = []
    for row in items():
        ids = encode(tokenizer, row["prompt"])
        if not ids or min(ids) < 0 or max(ids) >= text.vocab_size:
            raise ValueError(f"invalid token sequence {row['id']}")
        lengths.append(len(ids))
    print(
        "PASS tokenizer-compat prompts",
        len(lengths),
        "range",
        min(lengths),
        max(lengths),
    )
    return tokenizer


def exercise(model_dir=None, mapping=None, device="cpu"):
    """Compare native HF eager to instrumented outputs, using four experts only."""
    import torch
    from safetensors import safe_open
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    from experiments.cale.eager import instrument

    torch.manual_seed(42)
    real = model_dir is not None
    d, channels = (2048, 512) if real else (64, 32)
    cfg = Qwen4MoeTextConfig(
        hidden_size=d,
        moe_intermediate_size=channels,
        num_experts=4,
        num_experts_per_tok=2,
    )
    cfg._experts_implementation = "eager"
    module = Qwen4MoeTextExperts(cfg).to(dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        for name in ("gate_up_proj", "down_proj"):
            if real:
                key = expert_key(0, name)
                with safe_open(
                    str(model_dir / mapping[key]), framework="pt", device="cpu"
                ) as f:
                    getattr(module, name).copy_(f.get_slice(key)[:4])
            else:
                getattr(module, name).normal_(std=0.1)
        module.to(device)
        hidden = torch.randn(5, d, dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[0, 1], [2, 3], [3, 0], [2, 1], [0, 2]], device=device)
        weights = torch.tensor([[0.75, 0.25]] * 5, device=device)
        expected = module(hidden, ids, weights)
        if not torch.isfinite(expected).all() or not expected.any():
            raise ValueError("invalid unmasked reference")
        meter = TraceMeter((1, 4, channels), top_k=2)
        with instrument([module], meter=meter, prefix=2):
            traced = module(hidden, ids, weights)
        scores = meter.finish(3)
        if not math.isfinite(float(scores.sum())) or not scores.any():
            raise ValueError("invalid trace")
        mask = torch.ones(1, 4, channels, dtype=torch.bool)
        with instrument([module], keep=mask):
            kept = module(hidden, ids, weights)
        mask[:, :, ::2] = False
        with instrument([module], keep=mask):
            cut = module(hidden, ids, weights)
        with instrument([module], keep=torch.zeros_like(mask)):
            empty = module(hidden, ids, weights)
        for output in (traced, kept, module(hidden, ids, weights)):
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if empty.any() or torch.equal(cut, expected) or not torch.isfinite(cut).all():
            raise ValueError("mask intervention did not work")
        print(
            "PASS",
            "layer 0 experts 0-3" if real else "synthetic",
            device,
            "BF16 native=traced=kept=restored, partial mask changed output, zero mask silenced",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    model_dir = args.root / "models/Qwen4-35B-A3B" / REVISION
    index = read(model_dir / "model.safetensors.index.json")
    mapping = check_index(index)
    check_tokenizer(model_dir)
    exercise(device=args.device)
    if not args.config_only:
        verify_files(args.root, model_dir, index)
        exercise(model_dir, mapping, args.device)


if __name__ == "__main__":
    main()
