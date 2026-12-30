"""Exchange a selected layer 38 head, then insert or restore individual factors at 39."""

import json
from contextlib import ExitStack

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_duet_gpu as duet
from experiments.cale import pivot_ferry_gpu as ferry
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_port_gpu as port
from experiments.cale import pivot_prism_gpu as scan
from experiments.cale import pivot_quill_edit_gpu as edit
from experiments.cale import pivot_splithead as p
from experiments.cale import pivot_turn_gpu as turn
from experiments.cale.causal_stats import check


def exchange(x, arm):
    if arm == "all":
        return ferry.swap(x, p.prev.HEADS)
    if arm == "undo":
        z = ferry.swap(x, p.SINGLES)
        out = ferry.swap(z, p.SINGLES)
        check(out.equal(x), "head reversal")
        return out
    if arm.startswith("rest"):
        ids = [i for i in p.prev.HEADS if i != int(arm[4:])]
    else:
        ids = [int(arm[1:])]
    return ferry.swap(x, ids)


def layer38(layer, b, h, arm, cache):
    def gain(_, args, out):
        cache["gain"] = out[2][:, -1].clone()
        cache["start"] = out[1][:, -1].clone()

    def attention(_, args, y):
        x = y[0] if isinstance(y, tuple) else y
        cache["variants"], _ = port.variants(cache["start"], x[:, -1], cache["gain"])

    def swap(_, args):
        return (exchange(args[0], arm),)

    def inject(_, args):
        x = args[0]
        v = x[:, -1]
        if arm in ("clean", "undo"):
            check(v.equal(cache["variants"]["clean"]), "reconstructed clean")
        if arm == "all":
            check(v.equal(cache["variants"]["value"]), "same injection coefficients")
        if arm == "clean":
            cache["clean"] = v.clone()
        if arm == "stream":
            v = cache["variants"]["pair"]
        if arm in p.SITES:
            cache[arm] = v.clone()
        if "." in arm:
            site, side = arm.split(".")
            check(v.equal(cache["clean"]), "control origin")
            v, _ = turn.rotate(cache["clean"], cache[site], side=side)
            delta = cache[site].double() - cache["clean"].double()
            change = v.double() - cache["clean"].double()
            cache["geometry"][arm] = torch.stack(
                [delta.norm(dim=1), change.norm(dim=1), (delta * change).sum(1)], dim=1
            ).tolist()
        if "." in arm or arm == "stream":
            out = x.clone()
            out[:, -1] = v
            return (out,)

    with ExitStack() as stack:
        if arm == "clean":
            stack.enter_context(layer.attn_hyper_connection.register_forward_hook(gain))
            stack.enter_context(layer.linear_attn.register_forward_hook(attention))
        elif arm != "stream" and "." not in arm:
            stack.enter_context(
                layer.linear_attn.out_proj.register_forward_pre_hook(swap)
            )
        stack.enter_context(
            layer.mlp_hyper_connection.register_forward_pre_hook(inject)
        )
        return st.forward(layer, b, h)


def factor_scores(lm, head, w, c0, v0, c, v, *, observe=None):
    last = {"last": torch.zeros(64, device=w.device, dtype=torch.long)}
    out = {}
    distances = {}

    def read(key, d, z):
        state = plane.states(d, z)
        out[key] = base.output(lm, head, state[:, None], last)

    for mode, d, here, peer in (("insert", c0, v0, v), ("repair", c, v, v0)):
        for key in ("gate", "up", "both", "gate186"):
            x = ferry.replace(d, here, peer, key)
            z = edit.project(x, w)
            read(mode + "." + key, d, z)
            if observe is not None and key != "gate186":
                observe(mode, key, d, here, peer, w, x, z)
            if key != "gate186":
                mirror, stats = ferry.reflect(d["shared"], z)
                distances[mode + "." + key] = stats.tolist()
                read(mode + "." + key + "_mirror", d, mirror)
    return out, distances


def step(layer, lm, head, i, t, *, observers=None):
    if i < 38:
        port.step(layer, lm, head, i, t)
        return
    b, rb = t["b"]
    h = t["states"]["clean"]
    rotated = st.forward(layer, rb, t["roll"])
    t["roll"] = rotated.cpu()
    responses = {}
    cache = {"geometry": {}}
    clean = reference = c0 = v0 = None
    with scan.cached(layer):
        for arm in p.ARMS:
            if i == 38:
                y = layer38(layer, b, h, arm, cache)
                responses[arm] = y[:, -1].cpu()
            else:
                x = h.clone()
                x[:, -1] = t["tails"][arm]
                y, c, v = duet.collect(layer, b, x)
                actual = scan.factors(c, v)
                if arm == "clean":
                    reference, c0, v0 = actual, c, v
                w = layer.mlp.shared_expert.down_proj.weight
                check(
                    edit.project(c["input"], w).equal(c["shared"]), "target projection"
                )
                native = base.output(lm, head, y, b)
                record = {
                    "scores": native,
                    "response": scan.measures(reference, actual),
                }
                if arm in p.SITES or "." in arm:
                    observer = None if observers is None else observers.get(arm)
                    scores, deltas = factor_scores(
                        lm, head, w, c0, v0, c, v, observe=observer
                    )
                    record.update(local=scores, mirror=deltas)
                responses[arm] = record
            if arm == "clean":
                clean = y
                check(y.roll(17, 0).equal(rotated), "row rotation")
                if i == 39:
                    other = base.output(lm, head, rotated, rb)
                    check(
                        all(
                            vv[-17:] + vv[:-17] == other[k] for k, vv in native.items()
                        ),
                        "rolled scores",
                    )
            check(y[:, :-1].equal(clean[:, :-1]), "prefix")
            if arm == "undo":
                check(y.equal(clean), "native restoration")
    if i == 38:
        t["states"] = {"clean": clean.cpu()}
        t["tails"] = responses
        t["geometry"] = cache["geometry"]
    else:
        check(responses["clean"] == responses["undo"], "cancel scores and factors")
        t["out"] = {"arms": responses, "geometry": t["geometry"]}


def run(dest, packed, source, folder, job):
    path = dest / f"splithead-{job}.json"
    prior = p.ROOT / "pivot-prism.json"
    ref = preflight.read(prior)
    check(
        dest.name == "pivot-389"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-splithead-inputs.json") == p.spec(),
        "plan",
    )
    check(ref["spec"] == p.prev.spec() and ref["selected"] == p.CHOICE, "selection")
    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, p.layout(job))
    )
    out.update(spec=p.spec(), prior=port.capture.file_hash(prior))
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
