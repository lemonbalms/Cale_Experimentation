"""Run factorial, mediator and control states through both frozen and live suffixes."""

import json
import time

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_cacao_gpu as old
from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_chicory_bridge as br
from experiments.cale import pivot_chicory_prefix as pre
from experiments.cale.causal_stats import check

port, prev, st = pre.port, br.prev, br.st


def endpoint(t, job, device):
    i = t["n"]
    tokens = t["b"][0]["x"][:, 40:56:3]
    check(
        tokens.tolist()
        == [[ord(c) - 33 for c in w] for pair in p.words(i)[job::3] for w in pair],
        "letter order",
    )
    rival = torch.tensor(
        [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair], device=device
    )
    return torch.stack([tokens[:, p.position(i)].long(), rival], 1)


def score(lm, head, y, ids):
    x = lm.hyper_connection_mixer(y[:, None])[:, 0]
    logits = head(x[:, None]).squeeze(1)
    check(torch.isfinite(logits).all(), "finite vocabulary")
    ranks, tokens = logits.topk(2)
    return torch.cat(
        [
            logits.gather(1, ids).double(),
            tokens.double(),
            ranks.double(),
            old.selected(x, head.weight, ids),
        ],
        1,
    ).tolist()


def propagate(t, i, r, v):
    states = t.pop("frozen")
    fp = {}
    alpha = {}
    for k, u in states.items():
        moved = u.cuda() + r["attention"]
        if i == 37:
            fp[k] = (moved + r["mlp"]).cpu()
        elif i == 38:
            a = r["before"]
            part = (moved.double() - a.double()) @ v
            alpha[k] = part.tolist()
            edit = (a.double() + part[:, None] * v).to(a.dtype)
            fp[k] = (edit + r["mlp"]).cpu()
        else:
            fp[k] = (moved + r["mlp"]).cpu()
    if i == 38:
        t["out"]["alpha"] = alpha
    t["frozen"] = fp


def suffix(layer, lm, head, t, i, v, job):
    b, rb = t["b"]
    x = t.pop("y").cuda()
    points = t.pop("last")
    check(x[:, -1].equal(points["native"].cuda()), "common state")
    permuted = st.forward(layer, rb, x.roll(17, 0))
    with br.reuse(layer):
        native, r = br.take(layer, b, x, False)
        check(native.roll(17, 0).equal(permuted), "permutation")
        propagate(t, i, r, v)
        check(t["frozen"]["native"].cuda().equal(native[:, -1]), "native frozen")
        after = {"native": native[:, -1].cpu()}
        for k in p.NAMES[1:]:
            before = prev.old.replace_last(x, points[k].cuda())
            y = st.forward(layer, b, before)
            check(y[:, :-1].equal(native[:, :-1]), "causal prefix")
            after[k] = y[:, -1].cpu()
        undo = st.forward(layer, b, x)
        check(undo.equal(native), "live suffix restoration")
    if i != 39:
        t.update(y=native.cpu(), last=after)
        return
    raw = prev.f.raw(lm, head, native[:, -1])
    check(
        raw.equal(prev.f.raw(lm, head, undo[:, -1]))
        and raw.roll(17, 0).equal(prev.f.raw(lm, head, permuted[:, -1])),
        "logit recovery",
    )
    ids = endpoint(t, job, raw.device)
    for read, grid in [("axis", t.pop("frozen")), ("live", after)]:
        t["out"][read] = {k: score(lm, head, grid[k].cuda(), ids) for k in p.NAMES}
    check(
        t["out"]["live"]["native"] == t["out"]["axis"]["native"], "same native readout"
    )
    t["out"]["restored"] = port.ferry.edit.digest(raw)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    name = dest / f"prefix-{job}.json"
    start = preflight.read(name)
    check(
        dest.name == "pivot-628"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-chicory-inputs.json")
        and start["job"] == job
        and start["axis"] == p.AXIS
        and len(start["rows"]) == p.CELLS,
        "design",
    )
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == p.spec()["index"] and head.bias is None, "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(start["weights"][k] == val for k, val in weights.items()), "decoder")
    mat = port.pack_model.tensor(
        source, index, preflight.PREFIX + "36.linear_attn.out_proj.weight"
    )
    layer36 = lm.layers[36].linear_attn.out_proj
    check(
        mat.dtype == torch.bfloat16
        and layer36.weight.cpu().equal(mat)
        and mat.shape == (2048, 4096),
        "head weight",
    )
    ref = port.ferry.edit.digest(mat)
    mixer = old.g.mixer.mix.m.parameters(lm.hyper_connection_mixer)[0]
    v = prev.old.prev.direction(folder)[0].cuda()
    prompts = p.encode(tok, job)
    check(lab_plan.digest(prompts) == start["tokens"], "prompts")
    trials = []
    for n, seq in enumerate(prompts):
        b, rb = [port.base.batch(lm, x) for x in (seq, seq[-17:] + seq[:-17])]
        b.pop("initial")
        rb.pop("initial")
        trials.append({"b": (b, rb), "n": n})
    clock = time.monotonic()
    for i in (36, 37, 38, 39):
        layer = lm.layers[i]
        layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, i))
        for n, t in enumerate(trials):
            if i == 36:
                t["input"] = pre.restore(folder, job, n, start["rows"][n])
                br.permute(layer, t)
                if n % 2:
                    z = trials[n - 1]
                    br.bridge(layer, z, t)
                    br.bridge(layer, t, z)
                    for row in (z, t):
                        row.pop("input")
                        row.pop("head")
            else:
                suffix(layer, lm, head, t, i, v, job)
            if n % 2:
                print("replayed", i, n + 1, flush=True)
        if i == 36:
            check(layer36.weight.cpu().equal(mat), "intact head projection")
        st.release(layer)
        st.progress(i, clock)
    check(
        all(
            w.equal(dict(lm.hyper_connection_mixer.named_parameters())[k])
            for k, w in zip(old.g.mixer.mix.m.p.WEIGHTS, mixer, strict=True)
        ),
        "intact mixer",
    )
    output = {
        "spec": p.spec(),
        "prefix": pre.sha(name),
        "job": job,
        "weights": weights,
        "rows": [t["out"] for t in trials],
        "projection": ref,
        "vocabulary": port.ferry.edit.digest(head.weight[33]),
        "mixer": old.g.mixer.mix.m.p.WEIGHTS,
        "undo_layers": 4,
        "permutation_layers": 4,
    }
    full.atomic(path, json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
