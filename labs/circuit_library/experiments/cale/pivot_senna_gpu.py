"""Read out the locked candidate in held-out blocks under length-matched controls."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_hyssop_mixer as mixer
from experiments.cale import pivot_senna as p
from experiments.cale import pivot_senna_prefix as pre
from experiments.cale import pivot_senna_rank as rank
from experiments.cale.causal_stats import check
from experiments.cale.pivot_tulsi_gpu import cross, vectors

prev, port = pre.prev, pre.port


def controls(x, alpha, v):
    origin = x.double()
    a, b = v[0].chunk(2)
    rot = torch.cat((b, -a))
    axes = torch.stack((v[0], rot, -rot, v[1], v[2]))
    motions = alpha[None, :, None] * axes[:, None]
    arms = prev.old.prev.axes.match(origin, motions, x.dtype)
    d = arms.double() - origin
    check(
        arms[0].equal((origin + motions[0]).to(x.dtype))
        and (arms.double() - d).to(x.dtype).equal(x.expand_as(arms)),
        "undo projection",
    )
    g = d.transpose(0, 1)
    gram = g @ g.transpose(-1, -2)
    return arms, [gram[z::2].sum(0).tolist() for z in range(2)]


def terminal(lm, head, weights, row, i, job, folder, v, winner):
    path = folder / f"terminal-{job}-{i}.safetensors"
    check(pre.sha(path) == row["sealed"], "native operands")
    dev = head.weight.device
    saved = load_file(str(path), device=str(dev))["final"]
    check(
        saved.shape == (4, 64, 8192) and saved.dtype == torch.bfloat16, "native shape"
    )
    a, m, t, l = saved

    def state(x):
        return ((x + m) + t) + l

    base = state(a)
    raw = prev.f.raw(lm, head, base)
    check(port.ferry.edit.digest(raw) == row["logits"], "whole vocabulary")
    target = torch.tensor(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[job::3] for w in pair],
        device=dev,
    )
    rival = torch.tensor(
        [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair], device=dev
    )
    frozen, ties = mixer.mix.freeze(raw, target)
    ids = torch.stack([target, rival, frozen, torch.full_like(target, 33)], 1)
    native, z = vectors(lm, weights, base)
    check(head(z[:, None]).squeeze(1).equal(raw), "mixer output")

    def score(x):
        return mixer.mix.pack(head(x[:, None]).squeeze(1), ids)

    out = {
        "baseline": mixer.mix.pack(raw, ids),
        "second_count": ties,
        "geometry": {},
        "arms": {},
    }
    k = p.WRITES.index(winner)
    probes = {}
    for name, index in (("put", k), ("omit", rank.N + k), ("full", -1)):
        alpha = torch.tensor(row["alpha"][index], device=dev, dtype=torch.float64)
        probes[name], out["geometry"][name] = controls(a, alpha, v)
    for j, arm in enumerate(p.ARMS):
        terms = {"base": native}
        scores = {}
        for name, edits in probes.items():
            terms[name], vec = vectors(lm, weights, state(edits[j]))
            scores[name] = score(vec)
        for op, left, right in [("put", "base", "put"), ("drop", "omit", "full")]:
            for label, vec in cross(terms[left], terms[right]).items():
                scores[op + label] = score(vec)
        out["arms"][arm] = scores
    recovered = probes["put"][0].double() - (probes["put"][0].double() - a.double())
    check(
        state(recovered.to(a.dtype)).equal(base)
        and prev.f.raw(lm, head, state(recovered.to(a.dtype))).equal(raw),
        "all logits restored",
    )
    out["restored"] = row["logits"]
    return out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    choice = dest / "selection.json"
    selected = preflight.read(choice)
    check(
        dest.name == "pivot-625" and not path.exists() and selected == rank.choose(),
        "selection lock",
    )
    prefix = dest / f"prefix-{job}.json"
    start = preflight.read(prefix)
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(
        pre.sha(idx) == p.spec()["index"]
        and lab_plan.digest(p.encode(tok, job)) == start["tokens"],
        "inputs",
    )
    tensors = port.ferry.verify(lm, source, preflight.check_index(preflight.read(idx)))
    check(all(start["weights"][k] == v for k, v in tensors.items()), "weights")
    v = prev.old.prev.direction(folder).to(head.weight.device)
    weights = mixer.mix.m.parameters(lm.hyper_connection_mixer)[0]
    rows = []
    for i in range(12, 24):
        rows.append(
            terminal(
                lm,
                head,
                weights,
                start["rows"][i],
                i,
                job,
                folder,
                v,
                selected["winner"],
            )
        )
        print("replayed", job, i, flush=True)
    check(
        all(
            w.equal(dict(lm.hyper_connection_mixer.named_parameters())[k])
            for k, w in zip(mixer.mix.m.p.WEIGHTS, weights, strict=True)
        ),
        "unchanged mixer",
    )
    data = {
        "winner": selected["winner"],
        "job": job,
        "spec": p.spec(),
        "prefix": pre.sha(prefix),
        "selection": pre.sha(choice),
        "rows": rows,
        "mixer": mixer.mix.m.p.WEIGHTS,
        "vocabulary": port.ferry.edit.digest(head.weight[33]),
    }
    full.atomic(path, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
