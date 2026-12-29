"""Offline compact Qwen4 reader with device-resident sparse lookup. Text only."""

import argparse
import ctypes
import time
from functools import cache
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

if __package__:
    from experiments.cale import lab_runtime as rt
else:
    import lab_runtime as rt


def encode(w, bits):
    if bits not in (4, 8):
        raise ValueError("4 or 8 bits")
    lim = 7 if bits == 4 else 127
    scale = w.float().abs().amax(-1, keepdim=True) / lim
    scale.masked_fill_(scale == 0, 1.0)
    x = (w.float() / scale).round().clamp(-lim, lim).to(torch.int8)
    if bits == 4:
        x = (x + 8).to(torch.uint8)
        x = x[..., ::2] | (x[..., 1::2] << 4)
    return x.contiguous(), scale.contiguous()


def unpack(q, scale, bits):
    if bits == 4:
        x = torch.stack([q & 15, q >> 4], -1).flatten(-2).float() - 8.0
    else:
        x = q.float()
    return (x * scale).bfloat16()


@cache
def library(path):
    fn = ctypes.CDLL(str(path)).unpack
    p = ctypes.c_void_p
    fn.argtypes = [p, p, p, ctypes.c_int, ctypes.c_int, p]
    fn.restype = ctypes.c_int
    return fn


def native(q, scale, bits, fn):
    if (
        bits not in (4, 8)
        or q.dtype != (torch.uint8 if bits == 4 else torch.int8)
        or not q.is_cuda
        or q.device != scale.device
        or scale.dtype != torch.float32
        or q.shape[-1] != 2048 * bits // 8
        or scale.shape != (*q.shape[:-1], 1)
        or not q.is_contiguous()
        or not scale.is_contiguous()
        or scale.numel() > 2**20
    ):
        raise ValueError("unexpected compressed weight layout")
    dst = torch.empty((*q.shape[:-1], 2048), dtype=torch.bfloat16, device=q.device)
    status = fn(
        q.data_ptr(),
        scale.data_ptr(),
        dst.data_ptr(),
        dst.numel() // 2,
        bits,
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"unpack failed {status}")
    return dst


class Table(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.register_buffer("keys", data["ids"].long())
        self.register_buffer("weight", data["values"])
        if not (
            len(self.keys) == len(self.weight)
            and (self.keys[1:] > self.keys[:-1]).all()
        ):
            raise ValueError("invalid sparse table")

    def forward(self, x):
        at = torch.searchsorted(self.keys, x.contiguous()).clamp_max(len(self.keys) - 1)
        return self.weight[at] * (self.keys[at] == x).unsqueeze(-1)


class Bank(nn.Module):
    def __init__(self, w, bits, fn, host):
        super().__init__()
        self.bits = bits
        self.fn = fn
        self.host = host
        self.active = [0]
        self.regions = ("packed",)
        self.variable = "offsets" in w
        width = 64
        if self.variable:
            if host:
                raise ValueError("variable banks must be resident")
            offsets = w["offsets"]
            width = offsets.shape[1]
            n = w["down"].shape[0]
            if (
                offsets.shape[0] != 256
                or width % 16
                or not 16 <= width <= 512
                or w["gu"].shape[0] != 2 * n
                or offsets.min() < 0
                or offsets.max() >= n
            ):
                raise ValueError("invalid variable bank")
            self.register_buffer("dual", torch.cat((offsets, offsets + n), dim=1))
        self.register_buffer("mask", torch.ones(256, width, dtype=torch.bool))
        for k, v in w.items():
            if host:
                setattr(self, k, v)
            else:
                self.register_buffer(k, v)

    def expand(self, key):
        q = getattr(self, key)
        if self.host:
            q = q.to(self.mask.device)
        if self.bits == 16:
            return q
        scale = getattr(self, key + "_scale")
        if self.host:
            scale = scale.to(q.device)
        value = (
            native(q, scale, self.bits, self.fn)
            if self.fn is not None
            else unpack(q, scale, self.bits)
        )
        if self.variable:
            return value[self.dual if key == "gu" else self.offsets]
        return value

    def forward(self, x, index, weights):
        from transformers.integrations.moe import (
            _grouped_linear,
            _unsort,
            _weighted_sum,
        )

        ordered, perm = index.flatten().sort()
        ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(
            0, dtype=torch.int32
        )
        k = index.shape[1]
        gu = self.expand("gu")
        gate, up = _grouped_linear(x[perm // k], gu, ends).chunk(2, -1)
        del gu
        z = nn.functional.silu(gate) * up
        z.mul_(self.mask[ordered])
        down = self.expand("down")
        y = _unsort(_grouped_linear(z, down, ends, is_transposed=True), perm)
        return _weighted_sum(y.view(*index.shape, -1), weights).to(x.dtype)


def load(root, host=False, fast=True, limit=10.2):
    from accelerate import init_empty_weights
    from transformers import (
        AutoConfig,
        AutoTokenizer,
        GenerationConfig,
        Qwen4MoeForConditionalGeneration,
    )

    root = Path(root)
    meta = rt.read(root / "compact.json")
    if meta["format"] not in ("compact64-v1", "compact-variable-v1"):
        raise ValueError("not compact")
    free, total = torch.cuda.mem_get_info()
    if free < limit * 2**30:
        raise RuntimeError("insufficient GPU memory")
    torch.cuda.set_per_process_memory_fraction(limit * 2**30 / total)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    config._experts_implementation = "eager"
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            m = Qwen4MoeForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(prev)
    m.model.visual = nn.Identity()
    m.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
    lm = m.model.language_model
    for layer in lm.layers:
        layer.mlp.experts = nn.Identity()
    lm.layers[1].ple.ple_embedding.ngram_embedding = nn.Identity()
    m.load_state_dict(load_file(root / "shared.safetensors"), assign=True, strict=True)
    m.eval().requires_grad_(False)
    lm.layers[1].ple.ple_embedding.ngram_embedding = Table(
        load_file(root / "sparse.safetensors")
    )
    fn = (
        library(root.resolve() / "unpack.so")
        if fast and (root / "unpack.so").exists()
        else None
    )
    for i, layer in enumerate(lm.layers):
        w = load_file(root / f"bank-{i:02}.safetensors")
        layer.mlp.experts = Bank(w, meta["bits"][i], fn, host)
    m.cuda()
    if not host and any(
        t.device.type != "cuda" for t in [*m.parameters(), *m.buffers()]
    ):
        raise RuntimeError("offload")
    return m, tok, meta


def set_mask(m, mask):
    if mask.shape != (40, 256, 64) or mask.dtype != torch.bool:
        raise ValueError("bad route")
    if any(layer.mlp.experts.variable for layer in m.model.language_model.layers):
        raise ValueError("64-slot routes incompatible with variable banks")
    current = mask.cuda()
    for i, layer in enumerate(m.model.language_model.layers):
        layer.mlp.experts.mask.copy_(current[i])


def choose(m, t, rows):
    return rt.batch(
        m,
        t,
        {"policy": {}, "examples": {g: [g] for g in rt.router.DOMAINS}},
        rows,
        always=True,
    )


def prompt(tok, q):
    return tok.apply_chat_template(
        [{"role": "user", "content": q}],
        add_generation_prompt=True,
        reasoning_effort="off",
        tokenize=False,
    )


@torch.inference_mode()
def generate(m, t, questions, limit=12, dense=False):
    t.padding_side = "left"
    texts = [
        t.apply_chat_template(
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )
        if dense
        else prompt(t, q)
        for q in questions
    ]
    x = t(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
    ids = m.generate(
        **x,
        max_new_tokens=limit,
        do_sample=False,
        use_cache=True,
        num_beams=1,
        pad_token_id=t.pad_token_id,
    )
    return t.batch_decode(ids[:, x.input_ids.shape[1] :], skip_special_tokens=True)


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("question")
    a.add_argument("--torch", action="store_true")
    a.add_argument("--choices", nargs=4)
    args = a.parse_args()
    start = time.monotonic()
    m, t, _ = load(Path(__file__).resolve().parent, fast=not args.torch)
    if args.choices:
        idx = choose(m, t, [{"question": args.question, "options": args.choices}])[0][
            "answer"
        ]
        print(args.choices[idx])
    else:
        print(generate(m, t, [args.question], 32)[0])
    print(
        "seconds",
        time.monotonic() - start,
        "peak_GiB",
        torch.cuda.max_memory_allocated() / 2**30,
    )


if __name__ == "__main__":
    main()
