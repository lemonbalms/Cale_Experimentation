"""Capture real terminal writes and cross three paths into the last shared expert."""

import json

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper as p
from experiments.cale import pivot_sumac_gpu as s
from experiments.cale.causal_stats import check
from experiments.cale.pivot_anise_gpu import native

g, m = s.g, s.m


def earlier(layer, t, params, restore):
    pairs = []

    def at_mlp(_, args, out):
        pairs.append([out[1][:, -1].clone(), out[2][:, -1].clone()])

    def write(_, args, out):
        pairs[-1][1] = s.c.product(out[:, -1], pairs[-1][1])

    with (
        layer.mlp_hyper_connection.register_forward_hook(at_mlp),
        layer.mlp.register_forward_hook(write),
    ):
        s.early(layer, t, params, restore)
    check(len(pairs) == 6, "38 calls")
    t["edges"] = [pairs[2], pairs[0]]
    for key, (a, b) in zip(("rest", "ref"), t["edges"], strict=True):
        check((a + b).cpu().equal(t["children"][key][:, -1]), "38 row identity")


def join(edges, bits):
    a, m, t = map(int, bits)
    return (edges[a][0] + edges[m][1]) + edges[t][2]


def terminal(layer, lm, head, t, folder, job):
    edges = t.pop("edges")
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
    check(len(reads) == 6, "39 calls")
    for pair, value in zip(edges, reads[:2], strict=True):
        pair.append(value)
    path = folder / f"bounds-{job}-{t['n']}.safetensors"
    orig = load_file(str(path))
    data = {}
    for bits in ("000", *p.WRITES):
        z = join(edges, bits)
        padded = z[:, None].expand(-1, 64, -1).contiguous()
        x = layer.mlp_hyper_connection(padded)[0][:, -1].cpu().contiguous()
        if bits in ("000", "111"):
            k = "rest" if bits == "000" else "ref"
            check(
                z.cpu().equal(orig[k + "/z"]) and x.equal(orig[k + "/x"]),
                "39 endpoint identity",
            )
        data[bits] = x
    cube = folder / f"cube-{job}-{t['n']}.safetensors"
    check(not cube.exists(), "fresh cube")
    save_file(data, str(cube))
    t["out"]["cube"] = g.port.capture.file_hash(cube)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    check(
        dest.name == "pivot-581"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-caper-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-577/trace-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    n = 0
    params = restore = None
    info = {}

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
            earlier(layer, t, params, restore)
        else:
            terminal(layer, lm, head, t, folder, job)
            native(t, lm, head, folder, job)
        print("verified", i, t["n"] + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(out["weights"] == prev["weights"] and len(out["rows"]) == n == 16, "coverage")
    out.update(spec=p.spec(), fold=counters, **info)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
