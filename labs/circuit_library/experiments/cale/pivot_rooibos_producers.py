"""Replay layer 36 at native inputs and isolate its head columns and residual writes."""

import torch

from experiments.cale import pack_model, preflight
from experiments.cale import pivot_hyssop_gpu as h
from experiments.cale import pivot_rooibos as p
from experiments.cale import pivot_tulsi_producers as old
from experiments.cale import pivot_tulsi_weights as weights
from experiments.cale.causal_stats import check
from experiments.cale.pivot_mint_gpu import columns

combine = old.combine


def exchange(a, b, head):
    check(
        a.shape == b.shape and a.shape[1] == 4096 and head in (21, 22, 23),
        "head bounds",
    )
    x = a.clone()
    x[:, columns(head)] = b[:, columns(head)]
    return x


def head_write(layer, row, other, head):
    r = row["op_inputs"]
    x = exchange(r["attention"], other["op_inputs"]["attention"], head)
    value = h.prev.f.old.project(layer.linear_attn.out_proj, x)
    return h.prev.s.c.product(value, r["attn_gain"])


def edit_head(w, v, read):
    check(w.shape == (2048, 4096), "36 head geometry")
    block = w[:, columns(22)]
    backup = block.clone()
    compact = block.contiguous()

    def apply(tag):
        block.copy_(compact)
        read(tag)

    try:
        return weights.experiment(compact, v, apply)
    finally:
        block.copy_(backup)


def run(layer, trials, source, index, v):
    check(layer.ple is None, "36 residual")
    for t in trials:
        old.native(layer, t)
        t["changed"]["h22"] = {}
        t["edited_head"] = {}
    for i, t in enumerate(trials):
        t["swaps"] = {
            k: head_write(layer, t, trials[i ^ 1], int(k[1:])) for k in p.HEADS
        }
    stats = {}
    attn = layer.linear_attn.out_proj.weight
    for name, w in (
        ("attention", attn),
        ("shared", layer.mlp.shared_expert.down_proj.weight),
        ("routed", layer.mlp.experts.ex.down),
        ("h22", attn),
    ):
        bank = "attention" if name == "h22" else name
        key = f"{preflight.PREFIX}36.{old.WRITE_KEYS[bank]}"
        raw = pack_model.tensor(source, index, key)
        check(w.cpu().equal(raw) and raw.dtype == torch.bfloat16, "source 36")
        seal = h.port.ferry.edit.digest(raw)
        del raw

        def read(cut, kind=name, producer=bank):
            for i, t in enumerate(trials):
                x, z, ref = old.evaluate(layer, t, producer)
                if kind == "h22":
                    hybrid = head_write(layer, t, trials[i ^ 1], 22)
                    if cut in ("before", "after"):
                        check(hybrid.equal(t["swaps"][kind]), "native head")
                    else:
                        t["edited_head"][cut] = hybrid
                if cut in ("before", "after"):
                    check(
                        x.equal(ref) and z.equal(t["operands"][producer]),
                        "native projection",
                    )
                else:
                    t["changed"][kind][cut] = z.clone()

        update = edit_head if name == "h22" else weights.experiment
        geo = update(w, v[0], read)
        check(h.port.ferry.edit.digest(w) == seal, "restored full bank")
        stats[name] = {"geometry": geo, "sha": seal}
        print("verified projection", name, weights.valid(geo), flush=True)
    for t in trials:
        t.pop("op_inputs")
        restored = h.st.forward(layer, t["b"][0], t.pop("source"))
        check(t.pop("native").equal(restored.cpu()), "complete layer 36")
        t["source"] = restored.cpu()
        t.pop("A")
        t.pop("M")
    return stats


def bridge(layer, t):
    r, (base, value, gain) = h.capture(layer, t)
    t["bridge"] = (h.prev.s.c.product(value, gain), r["M"])
    check(base.equal(combine(t["operands"], t["operands"], 0)), "36 operand identity")
    t["source"] = t.pop("native")
    check(inject(t, base).cpu().equal(t["source"][:, -1]), "37 bridge")
    t.pop("M")
    t.pop("A")


def inject(t, carry):
    attn, mlp = t["bridge"]
    return (carry + attn) + mlp


def hybrid(t, name):
    x = {**t["operands"], "attention": t["swaps"][name]}
    return combine(x, x, 0)


def parts(x, y, mask):
    if mask == 60:
        return inject(y, old.parts(x, y, 0))
    for name, n in p.HEADS.items():
        if mask in (n, p.OMIT[name]):
            return inject(x, hybrid(x if mask == n else y, name))
    check(0 <= mask <= 31, "operand mask")
    return inject(x, old.parts(x, y, mask))


def edited(x, y, name, cut, solo):
    if name == "h22":
        a = {**x["operands"], "attention": x["changed"][name][cut]}
        b = (
            {**a, "attention": x["edited_head"][cut]}
            if solo
            else {**y["operands"], "attention": y["changed"][name][cut]}
        )
        first, second = combine(a, a, 0), combine(b, b, 0)
    else:
        first, second = old.edited(x, y, name, cut, solo)
    return inject(x, first), inject(x, second)
