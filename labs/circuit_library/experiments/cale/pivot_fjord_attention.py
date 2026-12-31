"""Replay the attention module itself, keeping the recipient indexer and shared KV groups."""

from contextlib import ExitStack

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import linear

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_tributary_bridge as base
from experiments.cale.causal_stats import check


def indices(h, k):
    start = 512 * h + 256 * int(k == "G")
    return torch.arange(start, start + 256)


def pack(w, path):
    original = {
        str(h) + k: w.index_select(0, indices(h, k).to(w.device)).cpu()
        for h in p.HEADS
        for k in ("Q", "G")
    }
    if not path.exists():
        save_file(original, str(path))
    saved = load_file(str(path))
    check(
        set(saved) == set(original)
        and all(v.dtype == w.dtype and v.equal(original[k]) for k, v in saved.items()),
        "query row identity",
    )
    return saved, {k: base.pre.digest(v) for k, v in saved.items()}


def query_rows(w, hidden, raw, saved):
    check(linear(hidden, w).equal(raw), "query projection")
    out = {}
    for name, values in saved.items():
        h, k = int(name[0]), name[1]
        ix = indices(h, k).to(w.device)
        cut = w.index_fill(0, ix, 0)
        recovered = cut.index_copy(0, ix, values.to(w.device))
        check(
            recovered.equal(w) and linear(hidden, recovered).equal(raw),
            "query restoration",
        )
        blank = linear(hidden, cut)[:, -1].contiguous()
        check(blank.equal(raw[:, -1].index_fill(1, ix, 0)), "query knockout")
        out[name] = blank
    return out


def snapshot(layer, t, pack_rows):
    att = layer.self_attn
    src = {}

    def inputs(_, args, kwargs):
        check(kwargs.get("cache") is None and not src, "cache")
        src.update(args=args, kwargs=kwargs)

    def query(mod, args, value):
        check(value.shape == (64, 64, 8192), "q and sigmoid gate rows")
        src["q"] = value[:, -1].contiguous()
        src["off"] = query_rows(mod.weight, args[0], value, pack_rows)

    def capture(k):
        def take(_, args, value):
            check(value.shape == (64, 64, 512), "KV layout")
            src[k] = value

        return take

    with ExitStack() as stack:
        stack.enter_context(att.register_forward_pre_hook(inputs, with_kwargs=True))
        stack.enter_context(att.q_proj.register_forward_hook(query))
        stack.enter_context(att.k_proj.register_forward_hook(capture("k")))
        stack.enter_context(att.v_proj.register_forward_hook(capture("v")))
        out = base.st.forward(layer, t["b"][0], t["input"]["x"])
    check(out[:, -1].cpu().equal(t["input"]["y"]), "unchanged attention capture")
    return src


def query_mix(a, b, mask):
    x, y = a.unflatten(1, (16, 2, 256)), b.unflatten(1, (16, 2, 256))
    return torch.stack(
        [y[:, :, j] if mask & (1 << j) else x[:, :, j] for j in (0, 1)], 2
    ).flatten(1)


def replay(att, src, other, mask, off=None):
    q = query_mix(src["q"], other["q"], mask) if off is None else src["off"][off]

    def query(_, args, out):
        check(out[:, -1].equal(src["q"]), "repeat query")
        return base.prev.old.replace_last(out, q)

    def kv(key, flag):
        def replace(_, args, out):
            check(out.equal(src[key]), "repeat keys and values")
            return other[key] if mask & flag else out

        return replace

    heads = []

    def read(_, args):
        heads.append(base.prev.last(args[0]).clone())

    with ExitStack() as stack:
        stack.enter_context(att.q_proj.register_forward_hook(query))
        stack.enter_context(att.k_proj.register_forward_hook(kv("k", 4)))
        stack.enter_context(att.v_proj.register_forward_hook(kv("v", 8)))
        stack.enter_context(att.o_proj.register_forward_pre_hook(read))
        att(*src["args"], **src["kwargs"])
    check(len(heads) == 1, "one read")
    return heads[0]


def endpoints(layer, rows, j, src, other):
    att = layer.self_attn
    h = rows[j]["input"]["heads"].cuda()
    opposite = rows[1 - j]["input"]["heads"].cuda()
    states = {mask: replay(att, src, other, mask) for mask in range(16)}
    check(
        states[0].equal(h) and states[15].equal(opposite), "natural attention corners"
    )
    conditions = {"native": h}
    for head in p.HEADS:
        ix = base.columns([head]).to(h.device)
        for mask in range(1, 16):
            conditions[p.arm(head, mask)] = base.exchange(h, states[mask], ix)
        for k in ("Q", "G"):
            cut = replay(att, src, other, 0, str(head) + k)
            check(cut.equal(base.exchange(h, cut, ix)), "isolated query rows")
            conditions[p.arm(head, "off" + k)] = cut
    check(replay(att, src, other, 0).equal(h), "attention undo")
    w = att.o_proj.weight
    v = base.project(w, *conditions.values())
    return dict(zip(conditions, v, strict=True))
