"""Intervene on fresh physical copies of W_V and restore from a separate CPU patch."""

import copy
import hashlib
import json
import time
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import (
    atlas_calib,
    duet_ops,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    preflight,
    trio_data,
    trio_plan,
)
from experiments.cale import lab_stream as st
from experiments.cale import readmap as p
from experiments.cale.causal_stats import check


def fingerprint(t):
    return hashlib.sha256(
        t.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def basis(x, site):
    """Use known label differences, fitting only on previously archived study 237."""
    check(
        x.ndim == 2
        and x.shape[0] == 96
        and x.shape[1] >= 9
        and torch.isfinite(x).all().item(),
        "fit shape",
    )
    means = x.double().reshape(16, 6, -1).mean(0)
    incidence = torch.zeros(6, 4, dtype=torch.float64)
    for j, pair in enumerate(trio_plan.PAIRS):
        a, b = ("ABCD".index(c) for c in pair)
        incidence[j, a], incidence[j, b] = -1, 1
    centered = incidence.T @ means / 4
    contrasts = (centered[1:] - centered[:1]).T
    rng = torch.Generator().manual_seed(300017 + site)
    raw = torch.cat(
        [contrasts, torch.randn(x.shape[1], 6, generator=rng, dtype=torch.float64)],
        dim=1,
    )
    q, r = torch.linalg.qr(raw, mode="reduced")
    check(
        float(r.diag().abs().min()) > 1e-8
        and torch.allclose(q.T @ q, torch.eye(9, dtype=q.dtype), atol=1e-9, rtol=0),
        "rank",
    )
    return q.split(3, dim=1)


def prepare(linear, space):
    """Always edit CPU copies. The reverse patch is serialized before recovery."""
    orig = linear.weight.detach().cpu().contiguous()
    check(
        orig.dtype == torch.bfloat16
        and orig.ndim == 2
        and orig.shape[1] == space[0].shape[0],
        "v weight",
    )
    w = orig.double()
    factor = w @ space[0]
    length = float(factor.norm())
    check(length > 0, "empty projection")
    changed = {}
    norms, errors, counts = [], [], []
    for tag, right in zip(p.EDITS, space, strict=True):
        new = (w - factor @ right.T).to(orig.dtype)
        changed[tag] = new
        diff = new.double() - w
        counts.append(int((new != orig).sum()))
        norms.append(float(diff.norm()))
        if tag == "erase":
            errors.append(float((new.double() @ space[0]).norm()) / length)
        else:
            errors.append(float((diff @ space[0]).norm()) / length)
    patch = bytes(
        torch.bitwise_xor(changed["erase"].view(torch.int16), orig.view(torch.int16))
        .numpy()
        .tobytes()
    )
    restore = torch.frombuffer(bytearray(patch), dtype=torch.int16).reshape(orig.shape)
    recovered = torch.bitwise_xor(
        changed["erase"].clone().view(torch.int16), restore
    ).view(torch.bfloat16)
    check(
        torch.equal(recovered, orig) and fingerprint(recovered) == fingerprint(orig),
        "parameter recovery",
    )
    changed["restore"] = recovered
    ratios = [x / norms[0] for x in norms[1:]]
    check(
        max(errors) < 0.05
        and max(abs(x - 1) for x in ratios) <= 0.02
        and min(counts) > 0,
        "norm match",
    )
    info = {
        "weight": fingerprint(orig),
        "patch": hashlib.sha256(patch).hexdigest(),
        "shape": list(w.shape),
        "modified": counts,
        "lengths": norms,
        "ratios": ratios,
        "residual": errors[0],
        "control_response": errors[1:],
        "spaces": [fingerprint(t) for t in space],
    }
    copies = {}
    for key, v in changed.items():
        model = copy.deepcopy(linear)
        model.weight.copy_(v)
        check(
            model.weight.data_ptr() != linear.weight.data_ptr()
            and torch.equal(model.weight.cpu(), v),
            "matrix copy",
        )
        copies[key] = model
    check(fingerprint(linear.weight) == info["weight"], "source mutation")
    return copies, info


@contextmanager
def override(layer, module):
    previous = layer.self_attn.v_proj
    try:
        layer.self_attn.v_proj = module
        yield
    finally:
        layer.self_attn.v_proj = previous


def calibrated(root):
    fit = p.calibration(root)
    check(fit == preflight.read(p.ROOT / "readmap-fit.json"), "wrong fit")
    x = {i: [] for i in p.SITES}
    for seed in trio_plan.COHORTS["237"]:
        group = p.PANELS[seed]
        panel = {i: [None] * 48 for i in p.SITES}
        for j in range(3):
            values = load_file(root / group / f"private-{j}.safetensors")
            record = preflight.read(root / group / f"map-{j}.json")
            check(
                {key: fingerprint(v) for key, v in values.items()} == record["private"],
                "changed fit",
            )
            for i in p.SITES:
                panel[i][j::3] = values[str(i)].unbind(0)
        for i in p.SITES:
            x[i].extend(panel[i])
    return {i: basis(torch.stack(v), i) for i, v in x.items()}, lab_plan.digest(fit)


def advance(layer, info, states, module, capture):
    incoming = []

    def save(_, args):
        h = args[0]
        check(h.ndim == 3 and h.shape[:2] == (1, 94), "v input")
        incoming.append(h[0, duet_ops.U].detach().clone().cpu().double())

    with override(layer, module):
        hook = module.register_forward_pre_hook(save) if capture else None
        try:
            result = {
                k: st.forward(layer, limb_gpu.context(info, k), states[k]).cpu()
                for k in p.CONDITIONS
            }
        finally:
            if hook is not None:
                hook.remove()
    if capture:
        check(len(incoming) == 6, "calls")
        a, b, c, d, l, r = incoming
        return result, torch.stack([r - l, b - a, d - c])
    return result, None


def apply_layer(layer, i, info, branches, copies, fit):
    output = {}
    measurements = None
    cache = {}
    for tag, states in branches.items():
        action = tag.split(".")[0] if i in p.TAGS[tag] else "clean"
        cache_key = id(states), action
        if cache_key not in cache:
            if i in p.SITES:
                module = layer.self_attn.v_proj if action == "clean" else copies[action]
                new, observed = advance(layer, info, states, module, tag == "clean")
                if observed is not None:
                    measurements = observed
            else:
                new = {
                    k: st.forward(layer, limb_gpu.context(info, k), h).cpu()
                    for k, h in states.items()
                }
            cache[cache_key] = new
        output[tag] = cache[cache_key]
    if not fit and i >= min(p.SITES):
        check(
            output["restore"] is not output["clean"]
            and all(
                torch.equal(h, output["restore"][k]) for k, h in output["clean"].items()
            ),
            "restored hidden",
        )
    return output, measurements


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"map-{job}.json"
    private = folder / f"private-{job}.safetensors"
    check(
        folder.name == p.PANELS[seed] and not dest.exists() and not private.exists(),
        "destination",
    )
    fit = seed in trio_plan.COHORTS["237"]
    parent = folder.parent
    prior = p.source(parent, seed, job)
    spaces, digest = ({}, None) if fit else calibrated(parent)
    vectors, _, meta = atlas_calib.inventory(parent / "atlas-224")
    check(meta == trio_plan.old.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = trio_plan.tokens(seed, tok)
    check(c == trio_data.inputs()[str(seed)], "tokens")
    cases = {k: limb_gpu.initial(lm, ids, k) for k in prior["blocks"]}
    signals = {i: [] for i in p.SITES}
    energy = {str(i): [] for i in p.SITES}
    checks = {}

    def step(i, layer):
        copies = {}
        if i in p.SITES and not fit:
            copies, checks[str(i)] = prepare(layer.self_attn.v_proj, spaces[i])
        for k, item in cases.items():
            if i <= 24:
                states, info, prefix, _ = item
                if i == 24:
                    x, y = duet_ops.endpoint(
                        layer,
                        info["0"],
                        *duet_probe.labels(states, trio_plan.PAIRS[k % 6], vectors),
                    )
                limb_gpu.step(layer, i, item, None, None, False)
                if i == 24:
                    check(not any(prefix), "prefix")
                    states.update(l=x, u1=y)
                    cases[k] = (
                        info,
                        dict.fromkeys(("clean",) if fit else p.TAGS, states),
                    )
            else:
                info, branches = item
                updated, delta = apply_layer(layer, i, info, branches, copies, fit)
                if i in p.SITES:
                    check(
                        delta is not None and float(delta.norm(dim=1).min()) > 0,
                        "zero signal",
                    )
                    if fit:
                        signals[i].append(delta[0].clone())
                    else:
                        frac = torch.stack(
                            [
                                (delta @ b).square().sum(1) / delta.square().sum(1)
                                for b in spaces[i]
                            ],
                            dim=1,
                        )
                        energy[str(i)].append(frac.tolist())
                cases[k] = (info, updated)
        if i in p.SITES and not fit:
            check(
                fingerprint(layer.self_attn.v_proj.weight) == checks[str(i)]["weight"],
                "live matrix",
            )

    duet_probe.stream(lm, source, t, step)
    scores = []
    for (info, branches), ref in zip(cases.values(), prior["results"], strict=True):
        result = {
            tag: {
                k: st.decode(lm, head, h.cuda(), limb_gpu.context(info, k))[0]
                for k, h in branch.items()
            }
            for tag, branch in branches.items()
        }
        p.verify(result, ref["scores"], fit)
        scores.append(result)
    record = {
        "job": job,
        "seed": seed,
        "blocks": prior["blocks"],
        "rows": scores,
        "source": lab_plan.digest(prior),
        "rules": lab_plan.digest(p.RULES),
    }
    if fit:
        matrices = {str(i): torch.stack(x).contiguous() for i, x in signals.items()}
        record["private"] = {key: fingerprint(v) for key, v in matrices.items()}
        save_file(matrices, private)
    else:
        record.update(fit=digest, basis=checks, energy=energy)
    full.atomic(dest, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    print("map complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, p.PANELS)
