"""234. Follow U into raw K/V and into inputs to the attention output projection."""

import json
import time

import torch

from experiments.cale import atlas_calib, full, lab_plan, limb_gpu
from experiments.cale import duet_ops as op
from experiments.cale import duet_plan as p
from experiments.cale import duet_probe as probe
from experiments.cale import duet_read as read
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check

U = op.U


def run_layer(layer, meta, h, inject=None, mask="0", replace=None):
    check(
        layer.ple is None and layer.layer_type == "indexed_attention", "attention type"
    )
    raw = {}
    handles = []
    module = layer.self_attn

    def capture(tag):
        def hook(_, args, v):
            check(tag not in raw and v.shape[:2] == (1, 94), "key/value projection")
            raw[tag] = v[:, U].clone()
            if inject is not None and (mask in ("b", "undo") or tag == mask):
                result = v.clone()
                result[:, U] = inject[tag]
                if mask == "undo":
                    result[:, U] = raw[tag]
                    check(torch.equal(result, v), "undo projection")
                return result
            return v

        return hook

    def before(_, args):
        (z,) = args
        check("o" not in raw and z.shape[:2] == (1, 94), "output projection")
        raw["o"] = z.clone()
        if replace is None:
            return None
        positions, source = replace
        out = z.clone()
        ix = list(positions)
        out[:, ix] = source[:, ix]
        return (out,)

    try:
        handles.append(module.k_proj.register_forward_hook(capture("k")))
        handles.append(module.v_proj.register_forward_hook(capture("v")))
        handles.append(module.o_proj.register_forward_pre_hook(before))
        output = st.forward(layer, meta, h).cpu()
    finally:
        for handle in handles:
            handle.remove()
    check(set(raw) == {"k", "v", "o"}, "all projections")
    return output, raw


def apply(layer, meta, h, donor, modes):
    ordinary, x = run_layer(layer, meta, h)
    # The donor shares this incoming suffix. Vary only U.
    changed = op.splice(h, donor)
    alternate, y = run_layer(layer, meta, changed)
    check(torch.equal(ordinary[:, :U], alternate[:, :U]), "early influence")
    check(all(not torch.equal(x[k], y[k]) for k in ("k", "v")), "unchanged projection")
    both, b = run_layer(layer, meta, h, y, "b")
    check(
        torch.equal(both[:, U + 1 :], alternate[:, U + 1 :])
        and torch.equal(b["o"][:, U + 1 :], y["o"][:, U + 1 :]),
        "K+V suffix",
    )
    out = {}
    for key in modes:
        if key == "0":
            v = ordinary
        elif key == "b":
            v = both
        elif key in read.DESTINATIONS:
            v, _ = run_layer(layer, meta, h, replace=(read.DESTINATIONS[key], b["o"]))
            if key == "all":
                check(torch.equal(v[:, U + 1 :], both[:, U + 1 :]), "destinations")
        else:
            check(key in ("k", "v", "undo"), "unknown input")
            v, _ = run_layer(layer, meta, h, y, key)
            if key == "undo":
                check(torch.equal(v, ordinary), "undo block")
        # Keep U on the recipient trajectory. Retain only its downstream consequences.
        out[key] = op.splice(v, ordinary)
    return out


class Projection:
    def __init__(self, x, y, info):
        self.info = info
        self.depth = 0
        self.states = {"pass": {(): x}, "cut": {(): y}}

    def advance(self, i, layer):
        if i not in p.TARGET:
            for states in self.states.values():
                for key, v in states.items():
                    states[key] = st.forward(layer, self.info, v).cpu()
        else:
            check(i == p.TARGET[self.depth], "order")
            updated = {}
            for mode, other in (("pass", "cut"), ("cut", "pass")):
                blank = ("0",) * self.depth
                source = self.states[other][blank]
                dest = {}
                for key, h in self.states[mode].items():
                    options = dict.fromkeys(
                        path[self.depth]
                        for path in read.PATHS.values()
                        if path[: self.depth] == key
                    )
                    for choice, out in apply(
                        layer, self.info, h, source, options
                    ).items():
                        dest[(*key, choice)] = out
                updated[mode] = dest
            self.states = updated
            self.depth += 1
        for group in self.states.values():
            ref = group[("0",) * self.depth]
            check(
                all(
                    torch.equal(v[:, : U + 1], ref[:, : U + 1]) for v in group.values()
                ),
                "receiver trajectory",
            )
            check(torch.equal(group[("undo",) * self.depth], ref), "restored sequence")

    def decode(self, lm, head):
        return {
            f"{mode}.{k}": st.decode(lm, head, states[path].cuda(), self.info)[0]
            for mode, states in self.states.items()
            for k, path in read.PATHS.items()
        }


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"head-{job}.json"
    check(folder.name == read.PANELS[seed] and not dest.exists(), "destination")
    prior = read.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == p.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = p.tokens(seed, tok)
    from experiments.cale import duet_data

    check(c == duet_data.inputs()[str(seed)], "tokens")
    blocks = list(range(job, 24, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                s, info, prefix, _ = item
                check(not any(prefix), "prefix")
                l, plus = probe.labels(s, p.PAIRS[k % 6], vectors)
                cases[k] = Projection(
                    *op.endpoint(layer, info["0"], l, plus), info["0"]
                )
            else:
                item.advance(i, layer)

    probe.stream(lm, source, t, step)
    scores = []
    for k, model in cases.items():
        z = model.decode(lm, head)
        read.replay(z, prior["results"][prior["blocks"].index(k)]["scores"])
        scores.append(z)
    rec = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "scores": scores,
        "source": lab_plan.digest(prior),
        "rules": lab_plan.digest(read.RULES),
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("head complete", seed, job, flush=True)


if __name__ == "__main__":
    probe.cli(run, read.PANELS)
