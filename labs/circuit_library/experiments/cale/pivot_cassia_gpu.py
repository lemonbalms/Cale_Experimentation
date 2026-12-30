"""Interchange individual native writes between aligned cues before evaluating up140."""

import json
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_anise_math as axes
from experiments.cale import pivot_caper_gpu as caper
from experiments.cale import pivot_cassia as p
from experiments.cale import pivot_sumac_gpu as s
from experiments.cale.causal_stats import check
from experiments.cale.pivot_parallax_gpu import PrefixFold


def native(t, lm, head, folder, job):
    path = folder / f"bounds-{job}-{t['n']}.safetensors"
    check(g.port.capture.file_hash(path) == t["out"]["sealed"], "sealed")
    row = load_file(str(path), device=str(head.weight.device))
    logits = s.f.raw(lm, head, row["ref/final"])
    t["out"]["baseline"] = m.vocab.pack(
        logits, row["tokens"][:, p.position(t["n"])].long()
    )


g, m = s.g, s.m


def flip(x):
    return x.index_select(0, torch.arange(len(x), device=x.device) ^ 1)


def controls(x, y):
    src = x.double()
    delta = y.double() - src
    a, b = delta.chunk(2, dim=1)
    rot = torch.cat([b, -a], 1)
    v = axes.match(src, torch.stack([delta, rot, -rot]), x.dtype)
    check(v[0].equal(y), "edge donor")
    move = (v.double() - src).transpose(0, 1)
    gram = move @ move.transpose(-1, -2)
    return [*v, flip(y)], [gram[z::2].sum(0).tolist() for z in (0, 1)]


def terminal(layer, lm, head, t, folder, job, pair):
    edges = t.pop("edges")[1]
    reads = []

    def gain(_, args, out):
        reads.append(out[2][:, -1].clone())

    def attention(_, args, out):
        y = out[0] if isinstance(out, tuple) else out
        reads[-1] = s.c.product(y[:, -1], reads[-1])

    with (
        layer.attn_hyper_connection.register_forward_hook(gain),
        layer.self_attn.register_forward_hook(attention),
    ):
        s.record(layer, lm, head, t, folder, job)
    check(len(reads) == 6 and t["n"] % 2 == len(pair), "aligned endpoints")
    edges.append(reads[1])
    # s.record sees the removed stream first, then ref.
    path = folder / f"bounds-{job}-{t['n']}.safetensors"
    data = load_file(str(path))

    def evaluate(parts, verify=False):
        z = (parts[0] + parts[1]) + parts[2]
        padded = z[:, None].expand(-1, 64, -1).contiguous()
        x = layer.mlp_hyper_connection(padded)[0][:, -1]
        u = s.f.old.project(layer.mlp.shared_expert.up_proj, x)[:, 140]
        if verify:
            check(
                z.cpu().equal(data["ref/z"])
                and x.cpu().equal(data["ref/x"])
                and u.cpu().equal(data["ref/up"][:, 140]),
                "exact native join",
            )
        return u

    evaluate(edges, True)
    pair.append((edges, t["out"]))
    if len(pair) == 1:
        return
    for n, (host, out) in enumerate(pair):
        donor = pair[1 - n][0]
        out["paths"] = {}
        for j, tag in enumerate(p.EDGES):
            arms, geo = controls(host[j], donor[j])
            scores = []
            for candidate in arms:
                parts = list(host)
                parts[j] = candidate
                scores.append(evaluate(parts).tolist())
            out["paths"][tag] = {"up": scores, "gram": geo}
    pair.clear()


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    check(
        dest.name == "pivot-593"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-cassia-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-589/trace-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    n = 0
    params = restore = None
    info = {}
    pair = []

    def step(layer, lm, head, i, t):
        nonlocal n, params, restore
        if i == 0:
            t.update(n=n, calls=[], geometry={})
            n += 1
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        if i == 38:
            if t["n"] == 0:
                params, restore, info["blocks"] = m.configure(
                    layer.linear_attn.out_proj, folder, job
                )
                check(info["blocks"] == prev["blocks"], "prior U")
            caper.earlier(layer, t, params, restore)
        else:
            terminal(layer, lm, head, t, folder, job, pair)
            native(t, lm, head, folder, job)
        print("verified", i, t["n"] + 1, flush=True)

    with patch.object(g.base.fold, "Fold", PrefixFold):
        out = g.port.compute(
            packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
        )
    check(
        out["weights"] == prev["weights"]
        and not pair
        and len(out["rows"]) == n == 24
        and all("paths" in q for q in out["rows"]),
        "coverage",
    )
    out.update(spec=p.spec(), fold=counters, **info)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
