"""Evaluate the sealed head choices through every layer after the intervention."""

import json
import time

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_cacao_gpu as old
from experiments.cale import pivot_chicory_gpu as shared
from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_bridge as bridge
from experiments.cale import pivot_tributary_prefix as pre
from experiments.cale import pivot_tributary_rank as rank
from experiments.cale.causal_stats import check

port, prev, st = pre.port, bridge.prev, bridge.st
br = bridge.br
score = shared.score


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


def suffix(layer, lm, head, t, i, job):
    b, rb = t["b"]
    x = t.pop("y").cuda()
    points = t.pop("last")
    perm = st.forward(layer, rb, x.roll(17, 0))
    with br.reuse(layer):
        native = st.forward(layer, b, x)
        check(native.roll(17, 0).equal(perm), "permutation")
        after = {}
        for read in p.READS:
            check(x[:, -1].equal(points[read]["native"].cuda()), "baseline")
            states = {"native": native[:, -1].cpu()}
            for name in p.NAMES[1:]:
                new = prev.old.replace_last(x, points[read][name].cuda())
                y = st.forward(layer, b, new)
                check(y[:, :-1].equal(native[:, :-1]), "live causal prefix")
                states[name] = y[:, -1].cpu()
            after[read] = states
        undo = st.forward(layer, b, x)
        check(undo.equal(native), "suffix restored")
    if i != 39:
        t.update(y=native.cpu(), last=after)
        return
    raw = prev.f.raw(lm, head, native[:, -1])
    check(
        raw.equal(prev.f.raw(lm, head, undo[:, -1]))
        and raw.roll(17, 0).equal(prev.f.raw(lm, head, perm[:, -1])),
        "vocabulary recovery",
    )
    ids = endpoint(t, job, raw.device)
    for read, grid in after.items():
        t["out"][read] = {k: score(lm, head, grid[k].cuda(), ids) for k in p.NAMES}
    check(t["out"]["live"]["native"] == t["out"]["fixed"]["native"], "shared native")
    t["out"]["restored"] = pre.digest(raw)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    name = dest / f"prefix-{job}.json"
    start = preflight.read(name)
    check(
        dest.name == "pivot-638"
        and not path.exists()
        and start["spec"]
        == p.spec()
        == preflight.read(p.ROOT / "pivot-tributary-inputs.json")
        and start["job"] == job
        and start["tokens"] == rank.TOKENS[job]
        and len(start["rows"]) == p.CELLS,
        "design",
    )
    seal = dest / "selection.json"
    frozen = preflight.read(seal)
    check(frozen == rank.selection(p.ROOT), "precommitted order")
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == p.spec()["index"] and head.bias is None, "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(start["weights"][k] == val for k, val in weights.items()), "decoder")
    ref = pre.projection(lm.layers[35], source, index)
    check(ref == frozen["projection"], "projector")
    w = lm.layers[35].self_attn.o_proj.weight
    operators, packs = bridge.pack(
        w, frozen["order"], folder / f"columns-{job}.safetensors"
    )
    mixer = old.g.mixer.mix.m.parameters(lm.hyper_connection_mixer)[0]
    prompts = p.encode(tok, job)
    check(lab_plan.digest(prompts) == start["tokens"], "prompts")
    trials = []
    for n, seq in enumerate(prompts[: p.HOLDOUT]):
        b, rb = [port.base.batch(lm, x) for x in (seq, seq[-17:] + seq[:-17])]
        b.pop("initial")
        rb.pop("initial")
        trials.append({"b": (b, rb), "n": n})
    clock = time.monotonic()
    for i in (35, 36, 37, 38, 39):
        layer = lm.layers[i]
        layer.mlp.experts = port.grid.Grid(st.raw_experts(source, index, i))
        for n, t in enumerate(trials):
            if i == 35:
                t["input"] = pre.restore(folder, job, n, start["rows"][n])
                for key in ("heads", "value"):
                    t[key] = t["input"][key]
                if n % 2:
                    other = trials[n - 1]
                    bridge.replay(layer, other, t, operators)
                    bridge.replay(layer, t, other, operators)
                    for row in (other, t):
                        row.pop("heads")
                        row.pop("value")
            else:
                suffix(layer, lm, head, t, i, job)
            if n % 4 == 3:
                print("replayed", i, n + 1, flush=True)
        if i == 35:
            check(pre.digest(w) == ref, "intact projector")
            del operators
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
        "packs": packs,
        "selection": pre.sha(seal),
        "vocabulary": port.ferry.edit.digest(head.weight[33]),
        "mixer": old.g.mixer.mix.m.p.WEIGHTS,
        "undo_layers": 5,
        "permutation_layers": 5,
    }
    full.atomic(path, json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
