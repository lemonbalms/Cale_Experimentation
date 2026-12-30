"""Exact columnwise restoration screen using the clean and changed shared operands."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import (
    pack_model,
    preflight,
)
from experiments.cale import pivot_grove_gpu as prev
from experiments.cale import pivot_spruce as p
from experiments.cale.causal_stats import check

g, w = prev.g, prev.w


def verify(layer, source):
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    hashes = {}
    for key in ("gate_proj", "up_proj", "down_proj"):
        name = f"{preflight.PREFIX}38.mlp.shared_expert.{key}.weight"
        raw = pack_model.tensor(source, index, name)
        proj = getattr(layer.mlp.shared_expert, key)
        check(
            proj.bias is None
            and proj.weight.cpu().equal(raw)
            and raw.dtype == proj.weight.dtype == torch.bfloat16,
            "source tensor",
        )
        hashes[key] = g.iris.m.g.edit.digest(raw)
    return hashes


def inject(b, value, gate=None):
    scale = b["gate"] if gate is None else gate
    return b["res"] + w.product(b["routed"] + value * scale.sigmoid(), b["gain"])


def project(proj, x):
    # Preserve the original 4096x512 arithmetic grid.
    check(x.shape == (64, 512), "projection inputs")
    return proj(x.repeat(64, 1))[:64].clone()


def capture(layer, t, i, vectors):
    h = layer.mlp.shared_expert
    channels = []

    def mix(_, args, out):
        channels.append({})

    def hook(name):
        def grab(_, args, out):
            v = h.act_fn(out) if name == "act" else out
            channels[-1][name] = v.reshape(64, 64, 512)[:, -1].contiguous()

        return grab

    def down(_, args, out):
        x = args[0].reshape(64, 64, 512)[:, -1].contiguous()
        v = channels[-1]
        check(x.equal(v["act"] * v["up"]), "SiLU product")
        v["mid"] = x

    states = {}

    def keep(grid, a, b, key):
        states[p.NATIVE] = a
        states[key] = b
        return {
            "0": (b["res"] + w.product(a["total"], a["gain"])).cpu(),
            "15": inject(b, b["shared"]).cpu(),
        }, {}

    with (
        layer.mlp_hyper_connection.register_forward_hook(mix),
        h.gate_proj.register_forward_hook(hook("act")),
        h.up_proj.register_forward_hook(hook("up")),
        h.down_proj.register_forward_hook(down),
        patch.object(prev, "factorial", keep),
    ):
        prev.early(layer, t, i, vectors)
    check(
        len(channels) == len(p.old.ARMS) + 1
        and channels[0]["mid"].equal(channels[-1]["mid"]),
        "channel undo",
    )
    for key, v in zip(p.old.ARMS, channels[:-1], strict=True):
        if key in states:
            states[key].update(v)
            check(
                project(h.down_proj, v["mid"]).equal(states[key]["shared"]),
                "projection replay",
            )
    del t["cross"]
    t["record"] = {}
    return states


def single_grid(clean, changed, start):
    rows = changed.repeat(64, 1, 1)
    ix = torch.arange(64, device=rows.device)
    rows[ix, :, ix + start] = clean[:, ix + start].T
    return rows


def scan(proj, a, b):
    bank = []
    for start in range(0, 512, 64):
        rows = single_grid(a["mid"], b["mid"], start)
        changed = proj(rows.flatten(0, 1)).reshape(64, 64, 2048)
        bank.append(inject(b, changed).cpu())
    return bank


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()

    def operate(layer, slots):
        hashes = verify(layer, source)
        proj = layer.mlp.shared_expert.down_proj
        norm = proj.weight.double().norm(dim=0).tolist()
        for i, t in enumerate(slots):
            states = capture(layer, t, i, vectors)
            if i in p.SCAN:
                a, b = states[p.NATIVE], states["core"]
                t["bank"] = scan(proj, a, b)
                t["record"].update(
                    weights=hashes,
                    norm=norm,
                    native=a["mid"].tolist(),
                    changed=b["mid"].tolist(),
                )
        check(verify(layer, source) == hashes, "immutable projection")

    def late(layer, lm, head, t):
        if "bank" in t:
            ref = {}
            with ExitStack() as stack:
                w.hooks(stack, layer, ref, 7, True)
                w.g.st.forward(layer, t["b"][0], t["states"]["clean"])
            attn = w.product(ref["attn"], ref["attn_gain"])
            mlp = w.product(ref["mlp"], ref["mlp_gain"])

            def logits(x):
                y = x.to(attn.device) + attn + mlp
                z = head(lm.hyper_connection_mixer(y[:, None]))[:, 0]
                return z[:, [32, 34]].clone()

            full = logits(t["tails"]["core"])
            out = torch.stack(
                [logits(tail) for block in t.pop("bank") for tail in block]
            )
            check(
                torch.isfinite(out).all() and out.shape == (512, 64, 2), "channel scan"
            )
            t["record"].update(full=full.tolist(), clamped=out.tolist())
        w.late_native(layer, lm, head, t)

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "spruce", 436, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
