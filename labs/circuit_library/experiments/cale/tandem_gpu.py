"""Qwen4 factorial swaps. No early exit or cache substitution in primary arms."""

import gc
import json
import sys
import time
from pathlib import Path

import torch

from experiments.cale import axis_runtime as axis
from experiments.cale import binding_swap as local
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale import lookup_native as n
from experiments.cale import tandem_plan as p
from experiments.cale.causal_stats import check

TRACE = ("in", "mix", "pre_moe", "expert_in", "route", "weights", "expert_out", "out")


def factorial(h, sites, spec=p):
    """Use a consistent displacement at each site across both factorial designs."""
    check(len(h) == 8, "batch")
    sel = sites["both"]
    ix = torch.arange(8, device=h.device)
    x = h[:, sel]
    rotations = axis.rotations(x)
    out, lengths = {}, {}
    for donor, bit in spec.MASKS.items():
        mate = h[ix ^ bit]
        check(torch.equal(h[:, :-40], mate[:, :-40]), "unstable prefix at splice")
        v = mate[:, sel]
        (v0, _), (v1, _) = axis.rotated_arms(x, v, rotations)
        for site in (*spec.SITES, "other"):
            key = f"{donor}.{site}"
            where = sites[site]
            old = h[:, where]
            diff = mate[:, where]
            out[key + ".live"] = diff
            if site == "other":
                continue
            out[key + ".lock"] = diff
            idx = [sel.index(i) for i in where]
            den = axis.length(diff.double() - old.double())
            errs, cosines = [], []
            for j, changed in enumerate((v0, v1)):
                y = changed[:, idx]
                out[key + f".n{j}"] = y
                vec = y.double() - old.double()
                err = (axis.length(vec) - den).abs() / den.clamp_min(1e-30)
                check((err <= 1e-9).all(), "rotation")
                errs.append(err.max())
                cosines.append(
                    axis.dot(vec, diff.double() - old.double())
                    / den.square().clamp_min(1e-30)
                )
            lengths[key] = {
                "size": den.tolist(),
                "error": float(torch.stack(errs).max()),
                "cos": torch.stack(cosines).tolist(),
            }
        for suffix in ("live", "n0", "n1"):
            val = h.clone()
            for part in ("tag", "digits"):
                val[:, sites[part]] = out[f"{donor}.{part}.{suffix}"]
            check(torch.equal(val[:, sel], out[f"{donor}.both.{suffix}"]), "joint")
            for part in ("tag", "digits"):
                q = val.clone()
                q[:, sites[part]] = h[:, sites[part]]
                rest = "tag" if part == "digits" else "digits"
                u = h.clone()
                u[:, sites[rest]] = out[f"{donor}.{rest}.{suffix}"]
                check(torch.equal(q, u), "component removal")
                q[:, sites[part]] = out[f"{donor}.{part}.{suffix}"]
                check(torch.equal(q, val), "component restoration")
            val[:, sel] = x
            check(torch.equal(val, h), "base restoration")
    check(set(out) == set(spec.ARMS), "arms")
    return out, lengths


def probe(layer, b, h):
    values = {"in": h}

    def mix(_, args, res):
        values["mix"] = res[0]

    def residual(_, args, res):
        values["pre_moe"] = args[0]

    def experts(_, args, res):
        x, index, weight = args[:3]

        def view(t):
            return t.reshape(len(h), h.shape[1], -1)

        values["expert_in"] = view(x)
        route, perm = index.sort(-1)
        values["route"] = view(route)
        values["weights"] = view(weight.gather(-1, perm))
        values["expert_out"] = view(res)

    hooks = [
        layer.attn_hyper_connection.register_forward_hook(mix),
        layer.mlp_hyper_connection.register_forward_hook(residual),
        layer.mlp.experts.register_forward_hook(experts),
    ]
    try:
        z = st.forward(layer, b, h)
    finally:
        for hook in hooks:
            hook.remove()
    values["out"] = z
    check(set(values) == set(TRACE), "trace")
    return z, values


def compare(a, b, first):
    # Reduce on GPU. Each diagnostic is the maximum over one batch of eight.
    delta = torch.stack(
        [
            (a[k][:, :first].float() - b[k][:, :first].float()).abs().amax()
            for k in TRACE
        ]
    )
    values = delta.tolist()
    check(values[0] == 0, "unintended earlier input")
    return values


def final_state(layer, b, x):
    val = []

    def capture(_, args, out):
        val.append(args[0])

    hook = layer.mlp_hyper_connection.register_forward_hook(capture)
    try:
        z = st.forward(layer, b, x)
    finally:
        hook.remove()
    check(len(val) == 1, "no final expert input")
    return z[:, -1], val[0]


def send_full(x, sites, name, y):
    a = x.clone()
    a[:, sites[name.split(".")[1]]] = y.to(x.device)
    return a


def move(layer, b, x, branches, sites, first_step, entry, spec=p):
    if first_step:
        ref, record = probe(layer, b, x)
    else:
        ref = st.forward(layer, b, x)
    for j, key in enumerate(spec.ARMS):
        _, site, mode = key.split(".")
        first = sites[site][0]
        if first_step:
            inp = send_full(x, sites, key, branches[key])
        else:
            inp = branches[key].cuda()
        if first_step and site != "other" and mode == "live":
            z, observed = probe(layer, b, inp)
            entry[key] = compare(record, observed, first)
        else:
            z = st.forward(layer, b, inp)
        if mode == "lock":
            z[:, :first] = ref[:, :first]
        if first_step:
            # Retain five full variants on the device to bound host memory.
            branches[key] = z.contiguous() if j < 5 else z.cpu()
        else:
            branches[key].copy_(z)
    return ref.cpu()


def finish(layer, b, x, branches, native, lm, head, spec=p):
    def scores(last):
        return (
            torch.nn.functional.linear(lm.hyper_connection_mixer(last[:, None]), head)
            .squeeze(1)
            .float()
        )

    orig, base = final_state(layer, b, x)
    check(torch.equal(local.compose(layer, base), orig), "fixed native")
    out = {"base": scores(orig)}
    for key in spec.ARMS:
        z, hidden = final_state(layer, b, branches[key].cuda())
        fixed = base.clone()
        fixed[:, -1] = hidden[:, -1]
        out[key] = scores(z)
        out[key + ".fixed"] = scores(local.compose(layer, fixed))
    dense = torch.stack(list(out.values()))
    check(
        torch.isfinite(dense).all() and out["base"].tolist() == native,
        "reference mismatch",
    )
    return dense.cpu()


def keys(spec=p):
    return ["base"] + [k + end for k in spec.ARMS for end in ("", ".fixed")]


def checkpoints(layers):
    check(
        tuple(sorted(set(layers))) == tuple(layers)
        and 0 <= min(layers) <= max(layers) < 38,
        "cut order",
    )
    return zip(layers, (*layers[1:], None), strict=True)


@torch.inference_mode()
def run(folder, packed, source, job, smoke=False, spec=p):
    seed = spec.verify(folder)
    ref = preflight.read(folder / f"plain-{job}.json")
    check(ref["seed"] == seed and ref["rules"] == spec.SIGNED[seed], "wrong reference")
    signature = lab_plan.digest(ref)
    lm, head, tok = st.load_trunk(packed)
    rows, blocks, info = n.batches(seed, job, tok, lm, spec=spec)
    check(
        ref["input"] == info and ref["rows"] == lab_plan.digest(rows), "token mismatch"
    )
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    if smoke:
        blocks = blocks[:1]
    start = time.monotonic()

    def elapsed():
        return round(time.monotonic() - start, 2)

    def report(cut, i):
        print(
            "tandem",
            seed,
            job,
            cut,
            i,
            elapsed(),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )

    def load(i):
        layer = lm.layers[i]
        layer.mlp.experts = st.raw_experts(source, ix, i)
        return layer

    ids = [name for b in blocks for name in b["ids"]]
    positions = []
    for b in blocks:
        chunk = rows[b["offset"] : b["offset"] + 8]
        v = spec.sites(chunk[0])
        check(
            all(spec.sites(r) == v for r in chunk)
            and b["ids"] == [r["id"] for r in chunk],
            "row mismatch",
        )
        positions.append(v)
    # Preserve the unmodified order and batch of eight all the way through.
    h = [b.pop("initial") for b in blocks]
    for i in range(min(spec.LAYERS) + 1):
        layer = load(i)
        for j, b in enumerate(blocks):
            h[j] = st.forward(layer, b, h[j]).cpu()
        st.release(layer)
    report("base", 19)
    for cut, next_cut in checkpoints(spec.LAYERS):
        dst = folder / f"trial-{cut}-{job}.json"
        if not smoke and dst.exists():
            saved = preflight.read(dst)
            check(
                saved["seed"] == seed
                and saved["reference"] == signature
                and saved["cut"] == cut
                and saved["ids"] == ids
                and saved["rules"] == spec.SIGNED[seed],
                "conflicting result",
            )
            del saved
            for k in range(cut + 1, (next_cut or cut) + 1):
                layer = load(k)
                h = [
                    st.forward(layer, b, z).cpu()
                    for b, z in zip(blocks, h, strict=True)
                ]
                st.release(layer)
            continue
        begin = elapsed()
        current = h.copy()
        states = []
        logs = []
        for z, sites in zip(h, positions, strict=True):
            edits, lengths = factorial(z.cuda(), sites, spec)
            states.append({k: v.cpu() for k, v in edits.items()})
            logs.append({"trace": {}, "norms": lengths})
            if hasattr(spec, "source_gap"):
                logs[-1]["gap"] = spec.source_gap(z, sites)
        times = {}
        for i in range(cut + 1, 39):
            begin_layer = elapsed()
            layer = load(i)
            loaded = elapsed()
            for j, b in enumerate(blocks):
                current[j] = move(
                    layer,
                    b,
                    current[j].cuda(),
                    states[j],
                    positions[j],
                    i == cut + 1,
                    logs[j]["trace"],
                    spec,
                )
            if i == next_cut:
                h = current.copy()
            torch.cuda.synchronize()
            times[i] = [round(loaded - begin_layer, 2), round(elapsed() - loaded, 2)]
            st.release(layer)
            if i in (cut + 1, 29, 38):
                report(cut, i)
        begin_layer = elapsed()
        layer = load(39)
        loaded = elapsed()
        all_scores = []
        for j, b in enumerate(blocks):
            native = [ref["scores"][name] for name in b["ids"]]
            all_scores.append(
                finish(layer, b, current[j].cuda(), states[j], native, lm, head, spec)
            )
            states[j] = None
        torch.cuda.synchronize()
        times[39] = [round(loaded - begin_layer, 2), round(elapsed() - loaded, 2)]
        st.release(layer)
        result = {
            "seed": seed,
            "job": job,
            "cut": cut,
            "reference": signature,
            "rules": spec.SIGNED[seed],
            "ids": ids,
            "keys": keys(spec),
            "scores": torch.cat(all_scores, 1).tolist(),
            "diagnostic_order": list(TRACE),
            "logs": logs,
            "seconds": times,
            "elapsed": round(elapsed() - begin, 2),
        }
        del current, states
        if not smoke:
            full.atomic(
                dst, json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
            )
        report(cut, "smoke" if smoke else "verified")
        if smoke:
            print("trace", logs[0]["trace"][f"{next(reversed(spec.MASKS))}.both.live"])
            break
        gc.collect()


if __name__ == "__main__":
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        run(*map(Path, sys.argv[1:4]), int(sys.argv[4]), sys.argv[5:] == ["smoke"])
