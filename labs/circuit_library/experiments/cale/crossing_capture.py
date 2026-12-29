"""253. Reopen only 237/238, retaining private states on the inference host."""

import json
import time

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import (
    atlas_calib,
    duet_ops,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    readmap,
    readmap_gpu,
    trio_data,
    trio_plan,
)
from experiments.cale import crossing_center as c
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    root = folder.parent
    output = folder / f"calib-{job}.json"
    private = folder / f"private-{job}.safetensors"
    check(
        folder.name == c.PANELS[seed] and not output.exists() and not private.exists(),
        "destination",
    )
    _, prior = readmap.read(root, seed, job)
    vectors, _, meta = atlas_calib.inventory(root / "atlas-224")
    check(meta == trio_plan.old.old.previous.inputs()["calibration"], "directions")
    lm, head, tok = st.load_trunk(packed)
    ids, contract = trio_plan.tokens(seed, tok)
    check(contract == trio_data.inputs()[str(seed)], "input")
    cases = {k: limb_gpu.initial(lm, ids, k) for k in prior["blocks"]}
    tensors = {}

    def step(i, layer):
        activations = []

        def capture(_, args):
            h = args[0]
            check(h.ndim == 3 and h.shape[:2] == (1, 94), "shape")
            activations.append(h[0, 55].detach().cpu().double())

        site = i in readmap.SITES
        handle = (
            layer.self_attn.v_proj.register_forward_pre_hook(capture) if site else None
        )
        try:
            for k, item in cases.items():
                states, info, prefix, _ = item
                if i == 24:
                    a, b = duet_ops.endpoint(
                        layer,
                        info["0"],
                        *duet_probe.labels(states, trio_plan.PAIRS[k % 6], vectors),
                    )
                limb_gpu.step(layer, i, item, None, None, False)
                if i == 24:
                    states.update(l=a, u1=b)
                check(not any(prefix), "prefix drift")
                if site:
                    check(tuple(states) == readmap.CONDITIONS, "condition order")
        finally:
            if handle is not None:
                handle.remove()
        if site:
            check(len(activations) == 96, "number of U observations")
            v = torch.stack(activations).reshape(16, 6, -1)
            if seed in trio_plan.COHORTS["237"]:
                stored = load_file(
                    root / readmap.PANELS[seed] / f"private-{job}.safetensors"
                )[str(i)]
                check(
                    readmap_gpu.fingerprint(stored) == prior["private"][str(i)]
                    and torch.equal(v[:, 5] - v[:, 4], stored),
                    "contrast replay",
                )
            tensors[str(i)] = v.contiguous()

    duet_probe.stream(lm, source, t, step)
    logits = []
    for (states, info, _, _), ref in zip(cases.values(), prior["rows"], strict=True):
        scores = {
            k: st.decode(lm, head, h.cuda(), limb_gpu.context(info, k))[0]
            for k, h in states.items()
        }
        check(scores == ref["clean"], "endpoint replay")
        logits.append(scores)
    record = {
        "seed": seed,
        "job": job,
        "blocks": prior["blocks"],
        "rules": lab_plan.digest(c.RULES),
        "parent": lab_plan.digest(prior),
        "scores": logits,
        "private": {k: readmap_gpu.fingerprint(z) for k, z in tensors.items()},
    }
    save_file(tensors, private)
    full.atomic(
        output, json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print("calib", seed, job, "complete", flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, c.PANELS)
