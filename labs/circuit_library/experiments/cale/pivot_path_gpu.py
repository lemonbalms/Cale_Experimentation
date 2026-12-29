"""Exchange one pair inside each native batch. Never insert a donor answer token."""

import json
import time

import torch

from experiments.cale import full, lab_plan, shelf_plan
from experiments.cale import lab_stream as st
from experiments.cale import pivot_gate as gate
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_path as p
from experiments.cale import shelf_pack as kit
from experiments.cale.causal_stats import check

KO = slice(2, 4)


def region(e, name):
    return {
        "prefix": slice(e - 8, e),
        "cue": slice(e - 8, e - 7),
        "bridge": slice(e - 7, e),
        "post": slice(e, e + 18),
        "data": slice(e, e + 11),
        "tail": slice(e + 11, e + 18),
        "pre": slice(0, e),
    }[name]


def rotate(x):
    z = x.unflatten(-1, (-1, 2))
    return torch.stack((-z[..., 1], z[..., 0]), dim=-1).flatten(-2)


def source(h, e, tag):
    check(tag in p.SOURCE, "source condition")
    s = region(e, tag if tag in ("cue", "bridge") else "prefix")
    v = h[KO, s]
    w = v.flip(0)
    y = h.clone()
    if tag.startswith("rot"):
        z = rotate(w.float() - v.float())
        w = (v.float() + (z if tag == "rot+" else -z)).to(h.dtype)
    y[KO, s] = w
    if tag == "undo":
        y[KO, s] = y[KO, s].flip(0)
        check(y.equal(h), "undo")
    return y


def keep(h, changed, e, tag):
    y = h.clone()
    s = region(e, tag)
    y[KO, s] = changed[KO, s]
    return y


def transfer(tag, linear, e, memo):
    def hook(module, args, out):
        z = out[0] if isinstance(out, tuple) else out
        check(z.shape[0] == 8 and z.shape[1] >= e + 18 and tag not in memo, "attention")
        s = region(e, "post")
        if tag in ("clean", "prefix"):
            memo[tag] = z[KO, s].clone()
            return
        name, _, stage = tag.partition("_")
        check(name in ("send", "hold"), "direction")
        memo[tag] = True
        if stage and (stage == "linear") != linear:
            return
        y = z.clone()
        y[KO, s] = memo["prefix" if name == "send" else "clean"]
        return (y, *out[1:]) if isinstance(out, tuple) else y

    return hook


def step(layer, b, h, e, tag, i, memo):
    if i not in range(16, 20) or tag not in ("clean", "prefix", *p.ROUTES):
        return st.forward(layer, b, h)
    linear = layer.layer_type == "linear_attention"
    check(linear == (i < 19), "attention type")
    attn = layer.linear_attn if linear else layer.self_attn
    handle = attn.register_forward_hook(transfer(tag, linear, e, memo))
    try:
        return st.forward(layer, b, h)
    finally:
        handle.remove()


def branch(new, e, i):
    clean = new["clean"]
    if i == 15:
        new.update({tag: source(clean, e, tag) for tag in p.SOURCE})
        for tag in p.ROUTES:
            new[tag] = clean if tag.startswith("send") else new["prefix"]
    if i == 19:
        for tag in p.ROUTES:
            new[tag] = keep(clean, new[tag], e, "post")
        for tag in p.MASKS:
            new[tag] = keep(clean, new["prefix"], e, tag)
        check(keep(new["post"], clean, e, "post").equal(clean), "restore post")
    if i >= 15:
        check(new["undo"].equal(clean), "state undo")


@torch.inference_mode()
def main(dest, packed, source, folder, job):
    start = time.monotonic()
    file = dest / f"path-{job}.json"
    check(not file.exists(), "duplicate")
    native = p.native(dest.parent)[job]
    lm, head, meta, index, words, batches, _ = base.setup(packed, source, job)
    manifest = shelf_plan.kit(folder)
    edges = [meta[j // 32]["start"][2] for j in range(64)]
    check(
        words == native["items"]
        and all(
            b["last"][KO].eq(e + 17).all() for b, e in zip(batches, edges, strict=True)
        ),
        "positions",
    )
    states = [{tag: b["initial"] for tag in p.STEMS} for b in batches]
    scores = {tag: [] for tag in p.ARMS}
    for i, layer in enumerate(lm.layers):
        ex = st.raw_experts(source, index, i)
        layer.mlp.experts = ex
        parts = base.run.parts(layer, folder, manifest, i)
        for j, (b, e) in enumerate(zip(batches, edges, strict=True)):
            new = {}
            memo = {}
            for tag, h in states[j].items():
                part = parts.get("code.candidate" if tag == "reload" else tag)
                if part:
                    kit.apply(ex.gu, ex.down, part, erase=True)
                    if tag == "reload":
                        kit.apply(ex.gu, ex.down, part, erase=False)
                y = step(layer, b, h, e, tag, i, memo)
                new[tag] = y.cpu()
                if part:
                    if tag != "reload":
                        kit.apply(ex.gu, ex.down, part, erase=False)
                    check(kit.exact(ex.gu, ex.down, part), "physical restore")
                if i == 39:
                    rec = base.run.output(lm, head, y, b)
                    if tag in ("clean", "reload", "undo"):
                        check(rec == native["scores"][j], "raw native mismatch")
                    scores[tag].append(rec)
                del y
            check(new["clean"].equal(new["reload"]), "weight replay")
            if 16 <= i <= 19:
                check(set(memo) == {"clean", "prefix", *p.ROUTES}, "hooks")
            branch(new, e, i)
            states[j] = new
        check(
            sum(h.nbytes for arm in states for h in arm.values()) < 20 * 2**30,
            "host budget",
        )
        del ex, parts
        st.release(layer)
        st.progress(i, start)
    check(
        tuple(states[-1]) == p.ARMS and all(len(v) == 64 for v in scores.values()),
        "arms",
    )
    record = {
        **gate.metadata(job, meta),
        "study": lab_plan.digest(p.RULES),
        "scores": scores,
        "layers": 40,
        "undo": 25,
        "hooks": 4,
    }
    full.atomic(file, json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main(**vars(base.cli().parse_args()))
