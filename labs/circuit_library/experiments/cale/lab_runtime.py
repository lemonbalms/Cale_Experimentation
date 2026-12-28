"""Offline text-only runner. Requires only this folder and the installed GPU environment."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

if __package__:
    from experiments.cale import lab_quant as quant
    from experiments.cale import lab_router as router
else:
    import lab_quant as quant
    import lab_router as router


def read(path):
    return json.loads(path.read_text())


def verify(root):
    info = read(root / "manifest.json")
    if info["format"] != "mixed-circuits-v1":
        raise ValueError("wrong bundle")
    for key, hash_ in info["files"].items():
        path = (root / key).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("external dependency")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hash_:
                raise ValueError("bad file " + key)
    return info


def dispatch(q, cfg, always=False):
    train = {
        g: [router.features(s) for s in cfg["examples"][g]] for g in router.DOMAINS
    }
    domain = router.classify(q, train)
    choice = cfg["policy"].get(domain, "packed")
    return domain, "packed" if always else choice


class Experts(nn.Module):
    def __init__(self, weights, masks, stream, split=False):
        super().__init__()
        self.stream = stream
        self.split = split
        self.regions = ("packed", *router.DOMAINS)
        self.active = [0]
        indices = weights["index"].long()
        high = weights["high"]
        if (
            not torch.equal(indices, torch.nonzero(masks[0].flatten()).flatten())
            or high.shape != indices.shape
        ):
            raise ValueError("wrong expert index")
        # Positive values point into BF16, negative into INT8. Zero is absent.
        ids = torch.zeros(masks[0].numel(), dtype=torch.int32)
        ids[indices[high]] = torch.arange(1, 1 + int(high.sum()), dtype=torch.int32)
        ids[indices[~high]] = -torch.arange(
            1, 1 + int((~high).sum()), dtype=torch.int32
        )
        self.register_buffer("lookup", ids.view(masks[0].shape))
        self.register_buffer("masks", masks)
        self.host = {}
        for k, v in weights.items():
            if k not in ("index", "high"):
                if stream:
                    self.host[k] = v
                else:
                    self.register_buffer(k, v)

    def project(self, key, ids):
        """Read only selected low/high rows for a decode step."""
        dev = ids.device

        def vec(s, idx):
            name = key + s
            if self.stream:
                return self.host[name][idx.cpu()].to(dev)
            return getattr(self, name)[idx]

        value = ids.flatten().long()
        rows = torch.zeros((value.numel(), 2048), dtype=torch.bfloat16, device=dev)
        high = value > 0
        low = value < 0
        rows[high] = vec("_bf", value[high] - 1)
        idx = -value[low] - 1
        for pos, indices in zip(
            low.nonzero().flatten().split(8192), idx.split(8192), strict=True
        ):
            rows[pos] = quant.restore(vec("_q", indices), vec("_scale", indices))
        return rows.view(*ids.shape, 2048)

    def forward(self, x, index, weights):
        from transformers.integrations.moe import (
            _grouped_linear,
            _unsort,
            _weighted_sum,
        )

        batch = len(self.active)
        if x.size(0) % batch:
            raise ValueError("wrong routing batch")
        length = x.size(0) // batch
        k = index.size(1)
        ordered, perm = index.flatten().sort()
        ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(
            0, dtype=torch.int32
        )
        # Only materialize channels needed by at least one request in the batch.
        ids = self.lookup
        if 0 not in self.active:
            ids = ids * self.masks[sorted(set(self.active))].any(0)
        if length == 1:
            hit = torch.zeros(256, dtype=torch.bool, device=x.device)
            hit[ordered] = True
            ids = ids * hit[:, None]
        xx = x[perm // k]
        if self.split:
            gate = _grouped_linear(xx, self.project("gate", ids), ends)
            up = _grouped_linear(xx, self.project("up", ids), ends)
        else:
            # Match the reference GEMM layout, including BF16 rounding.
            gu = torch.cat([self.project(key, ids) for key in ("gate", "up")], dim=1)
            gate, up = _grouped_linear(xx, gu, ends).chunk(2, -1)
            del gu
        z = nn.functional.silu(gate) * up
        rows = torch.as_tensor(self.active, device=x.device)[perm // (k * length)]
        z.mul_(self.masks[rows, ordered])
        down = self.project("down", ids).transpose(1, 2).contiguous()
        y = _unsort(_grouped_linear(z, down, ends), perm)
        return _weighted_sum(y.view(*index.shape, -1), weights).to(x.dtype)


def load(root, stream=False, split=False):
    from accelerate import dispatch_model, init_empty_weights
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        GenerationConfig,
        Qwen4MoeForConditionalGeneration,
    )

    cfg = read(root / "runtime.json")
    devices = 1 if stream else 3
    if torch.cuda.device_count() < devices:
        raise ValueError("need three GPUs or --stream")
    for i in range(devices):
        free, total = torch.cuda.mem_get_info(i)
        if free < 9.2 * 2**30:
            raise RuntimeError("insufficient GPU headroom")
        torch.cuda.set_per_process_memory_fraction(
            min(12.75 * 2**30, free - 0.60 * 2**30) / total, i
        )
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True, trust_remote_code=False
    )
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    config._experts_implementation = "eager"
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            model = Qwen4MoeForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(prev)
    model.model.visual = nn.Identity()
    model.generation_config = GenerationConfig.from_pretrained(
        root, local_files_only=True
    )
    lm = model.model.language_model
    for layer in lm.layers:
        layer.mlp.experts = nn.Identity()
    lm.layers[1].ple.ple_embedding.ngram_embedding = quant.Table(root)
    model.load_state_dict(
        load_file(root / "shared.safetensors"), assign=True, strict=True
    )
    model.eval().requires_grad_(False)
    placements = {"model.visual": 0, "lm_head": 0}
    prefix = "model.language_model."
    for name in ("embed_tokens", "rotary_emb", "hyper_connection_mixer"):
        placements[prefix + name] = 0
    masks = np.unpackbits(
        np.frombuffer((root / "routes.bits").read_bytes(), np.uint8), bitorder="little"
    ).reshape(6, 40, 256, 512)
    for i, layer in enumerate(lm.layers):
        dev = 0 if stream or i < 15 else 1 if i < 29 else 2
        placements[prefix + f"layers.{i}"] = dev
        layer.mlp.experts = Experts(
            load_file(root / f"experts-{i:02}.safetensors"),
            torch.tensor(masks[:, i], dtype=torch.bool),
            stream,
            split,
        )
        layer.to(dev)
    model = dispatch_model(
        model, device_map=placements, skip_keys=["past_key_values", "cache"]
    )
    return model, tok, cfg


def batch(model, tok, cfg, rows, always=False, limit=96):
    if not rows:
        raise ValueError("empty batch")
    fixed = "options" in rows[0]
    if any(
        ("options" in r) != fixed or (fixed and len(r["options"]) != 4) for r in rows
    ):
        raise ValueError("inconsistent prompts")
    routes = [dispatch(r["question"], cfg, always) for r in rows]
    for l in model.model.language_model.layers:
        e = l.mlp.experts
        e.active = [e.regions.index(m) for _, m in routes]

    def prompt(r):
        return (
            router.text(r)
            if fixed
            else r["question"] + " Give only the final answer, without explanations."
        )

    tokens = [
        tok.apply_chat_template(
            [{"role": "user", "content": prompt(r)}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for r in rows
    ]
    size = max(map(len, tokens))
    pad = model.generation_config.pad_token_id
    dev = model.get_input_embeddings().weight.device
    if fixed:
        x = torch.tensor([s + [0] * (size - len(s)) for s in tokens], device=dev)
        lm = model.model.language_model
        h = lm(
            input_ids=x, attention_mask=torch.ones_like(x), use_cache=False
        ).last_hidden_state
        h = h[
            torch.arange(len(rows), device=h.device), [len(s) - 1 for s in tokens]
        ].to(dev)
        labels = [tok.encode(c, add_special_tokens=False)[0] for c in router.LETTERS]
        logits = nn.functional.linear(h, model.lm_head.weight[labels]).float()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid logits")
        answers = logits.argmax(-1).tolist()
    else:
        x = torch.tensor([[pad] * (size - len(s)) + s for s in tokens], device=dev)
        att = torch.tensor(
            [[0] * (size - len(s)) + [1] * len(s) for s in tokens], device=dev
        )
        seq = model.generate(
            input_ids=x,
            attention_mask=att,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=limit,
        )
        answers = [
            tok.decode(a[size:], skip_special_tokens=True).strip() for a in seq.tolist()
        ]
    return [
        {"id": r.get("id", "input"), "domain": d, "mask": m, "answer": ans}
        for r, (d, m), ans in zip(rows, routes, answers, strict=True)
    ]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument(
        "--split",
        action="store_true",
        help="reproduce the separate gate and up control",
    )
    p.add_argument("--packed", action="store_true")
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--ask")
    p.add_argument("--choices", nargs=4)
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    if a.verify:
        print("verified", verify(root)["format"], flush=True)
        if not a.ask and not a.input:
            return
    if a.ask:
        rows = [{"question": a.ask} | ({"options": a.choices} if a.choices else {})]
    elif a.input:
        rows = read(a.input)
    else:
        p.error("provide --ask or --input")
    if (
        any(set(r) - {"id", "question", "options"} for r in rows)
        or not 1 <= a.batch <= 24
    ):
        raise ValueError("supply only questions, optional IDs and choices")
    start = time.monotonic()
    model, tok, cfg = load(root, a.stream, a.split)
    load_s = time.monotonic() - start
    print("loaded", round(load_s, 2), flush=True)
    start = time.monotonic()
    outputs = []
    for fixed in (True, False):
        part = [r for r in rows if ("options" in r) == fixed]
        batch_size = a.batch if fixed else min(a.batch, 10)
        for i in range(0, len(part), batch_size):
            outputs.extend(batch(model, tok, cfg, part[i : i + batch_size], a.packed))
            if len(outputs) % 240 == 0 or len(part) < 30:
                print(
                    "processed",
                    len(outputs),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    result = {
        "outputs": outputs,
        "load_seconds": load_s,
        "seconds": time.monotonic() - start,
        "peak_gib": [
            round(torch.cuda.max_memory_allocated(i) / 2**30, 4)
            for i in range(1 if a.stream else 3)
        ],
    }
    if a.output:
        with a.output.open("x") as fp:
            json.dump(result, fp, ensure_ascii=False)
    else:
        if a.choices:
            outputs[0]["choice"] = a.choices[outputs[0]["answer"]]
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
