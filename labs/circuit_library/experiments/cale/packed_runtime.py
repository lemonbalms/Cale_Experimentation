"""Cold-load an exported Qwen4 text path without opening the parent checkpoint."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from experiments.cale import cross_masks, pack_model, preflight, protocol


class HostEmbedding(nn.Module):
    """Map the n-gram table outside Accelerate's parameter migration."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, ids):
        return nn.functional.embedding(ids, self.weight)


class PackedExperts(nn.Module):
    def __init__(self, weights, shape, fast=False):
        super().__init__()
        experts, channels = shape
        self.experts = experts
        self.width = channels
        self.fast = fast
        self.scratch = None
        index = weights["index"].long()
        if index.numel() and (
            index.min() < 0
            or index.max() >= experts * channels
            or (index[1:] <= index[:-1]).any()
        ):
            raise ValueError("invalid channel indices")
        offsets = torch.bincount(index // channels, minlength=experts).cumsum(0)
        self.register_buffer(
            "offsets", torch.cat((torch.zeros(1, dtype=torch.long), offsets)).int()
        )
        gather = torch.full((experts * channels,), -1, dtype=torch.int32)
        gather[index] = torch.arange(index.numel(), dtype=torch.int32)
        self.register_buffer("lookup", gather.view(experts, channels))
        for k in ("gate", "up", "down"):
            self.register_buffer(k, weights[k])

    def expand(self, routes, down=False):
        """Fill a transient batch or one layer's matrix, retaining original channel order."""
        ids = self.lookup if routes is None else self.lookup[routes]
        count, width = ids.shape
        dim = self.gate.shape[-1]
        if ids.is_cuda:
            from experiments.cale.packed_kernels import gather

            return gather(self.gate, self.up, self.down, ids, down, self.scratch)
        idx = ids.flatten().long()
        valid = idx >= 0

        def get(a):
            x = a.new_zeros((idx.numel(), dim))
            x[valid] = a[idx[valid]]
            return x.view(count, width, dim)

        if down:
            return get(self.down).transpose(1, 2).contiguous()
        return torch.cat((get(self.gate), get(self.up)), dim=1)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        from transformers.integrations.moe import (
            _batched_linear,
            _grouped_linear,
            _unsort,
            _weighted_sum,
        )

        x, ids = hidden_states, top_k_index.flatten()
        rows, k = top_k_index.shape
        if x.dtype != torch.bfloat16 or x.shape != (rows, self.gate.shape[-1]):
            raise ValueError("expected BF16 routed states")
        if rows <= 32 and self.fast and x.is_cuda:
            from experiments.cale.packed_kernels import direct

            y = direct(
                x, top_k_index, self.offsets, self.gate, self.up, self.down, self.width
            )
        elif rows <= 32:
            expanded = x.repeat_interleave(k, dim=0)
            gate, up = _batched_linear(expanded, self.expand(ids)).chunk(2, -1)
            z = nn.functional.silu(gate) * up
            y = _batched_linear(z, self.expand(ids, True))
        else:
            ordered, perm = ids.sort()
            hist = torch.histc(
                ordered.int(), bins=self.experts, min=0, max=self.experts - 1
            )
            ends = hist.cumsum(0, dtype=torch.int32)
            # Reuse the same scratch for two expert groups, then the down projection.
            # Split only between experts so no reduction changes order.
            ordered_x = x[perm // k]
            mid = self.experts // 2
            split = int(ends[mid - 1])
            chunks = []
            if split:
                chunks.append(
                    _grouped_linear(
                        ordered_x[:split], self.expand(slice(0, mid)), ends[:mid]
                    )
                )
            if split < len(perm):
                chunks.append(
                    _grouped_linear(
                        ordered_x[split:],
                        self.expand(slice(mid, None)),
                        ends[mid:] - split,
                    )
                )
            gate, up = torch.cat(chunks).chunk(2, -1)
            z = nn.functional.silu(gate) * up
            meter = getattr(self, "meter", None)
            if meter is not None:
                meter(z, ordered, perm, top_k_weights)
            y = _unsort(_grouped_linear(z, self.expand(None, True), ends), perm)
        return _weighted_sum(y.view(rows, k, -1), top_k_weights).to(x.dtype)


def device_map():
    mapping = {"model.visual": 0, "lm_head": 0}
    prefix = "model.language_model."
    for name in ("embed_tokens", "rotary_emb", "hyper_connection_mixer"):
        mapping[prefix + name] = 0
    for i in range(40):
        mapping[prefix + f"layers.{i}"] = 0 if i < 16 else 1 if i < 30 else 2
    return mapping


def skeleton(path: Path):
    from accelerate import init_empty_weights
    from transformers import (
        AutoConfig,
        GenerationConfig,
        Qwen4MoeForConditionalGeneration,
    )

    meta = preflight.read(path / "packed.json")
    if meta["format"] != pack_model.FORMAT or meta["revision"] != preflight.REVISION:
        raise ValueError("incorrect pack version")
    if len(meta["experts"]) != protocol.SHAPE[0] or len(set(meta["common"])) != len(
        meta["common"]
    ):
        raise ValueError("unexpected shard layout")
    for name in [*meta["experts"], *meta["common"]]:
        if Path(name).name != name or name not in meta["files"]:
            raise ValueError("invalid pack path")
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    config._experts_implementation = "eager"
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with init_empty_weights(include_buffers=False):
            model = Qwen4MoeForConditionalGeneration(config)
    finally:
        torch.set_default_dtype(dtype)
    model.model.visual = nn.Identity()
    model.generation_config = GenerationConfig.from_pretrained(
        path, local_files_only=True
    )
    lm = model.model.language_model
    for layer in lm.layers:
        layer.mlp.experts = nn.Identity()
    table = load_file(path / "lookup.safetensors")["table"]
    ple = lm.layers[1].ple.ple_embedding
    if table.shape != ple.ngram_embedding.weight.shape or table.dtype != torch.bfloat16:
        raise ValueError("wrong lookup")
    ple.ngram_embedding = HostEmbedding(table)
    state = {}
    for name in meta["common"]:
        for k, v in load_file(path / name).items():
            if not k.startswith(("model.visual.", "mtp.")):
                if k in state:
                    raise ValueError("duplicate weight key")
                state[k] = v
    model.load_state_dict(state, strict=True, assign=True)
    del state
    print("PASS shared weights", flush=True)
    return model, meta


def load(path: Path, *, fast=False):
    from accelerate import dispatch_model

    model, meta = skeleton(path)
    lm = model.model.language_model
    placements = device_map()
    # Place one layer at a time. Never accumulate an expanded copy of all layers.
    retained = np.zeros(protocol.SHAPE, dtype=bool)
    for i, (layer, name) in enumerate(zip(lm.layers, meta["experts"], strict=True)):
        bundle = load_file(path / name)
        retained[i].ravel()[bundle["index"].numpy()] = True
        pack_model.check_packed(bundle, retained[i])
        if any(bundle[n].size(1) != 2048 for n in ("gate", "up", "down")):
            raise ValueError("bad hidden dimension")
        layer.mlp.experts = PackedExperts(bundle, protocol.SHAPE[1:], fast=fast)
        layer.to(placements[preflight.PREFIX + str(i)])
        if (i + 1) % 10 == 0:
            print("layers", i + 1, flush=True)
    import hashlib

    if hashlib.sha256(cross_masks.packed(retained)).hexdigest() != meta["sha256"]:
        raise ValueError("channel mask changed")
    if any(t.is_meta for t in model.parameters()):
        raise ValueError("incomplete model")
    model.eval()
    model.requires_grad_(False)
    model = dispatch_model(
        model, device_map=placements, skip_keys=["past_key_values", "cache"]
    )
    if not all(t.is_cuda for t in [*model.parameters(), *model.buffers()]):
        raise ValueError("unexpected offload")
    # A single request stream owns the model. Each GPU shares one 640 MiB buffer.
    workspaces = {}
    for layer in lm.layers:
        expert = layer.mlp.experts
        dev = expert.gate.device
        if dev not in workspaces:
            workspaces[dev] = expert.gate.new_empty(160 * 1024 * 2048)
        expert.scratch = workspaces[dev]
    return model
