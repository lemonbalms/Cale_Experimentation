"""Apply three predicted relabelings and two controls to copies of the model."""

import copy
import json
import time

import torch

from experiments.cale import (
    atlas_calib,
    duet_ops,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    readmap,
    trio_data,
    trio_plan,
)
from experiments.cale import lab_stream as st
from experiments.cale import locus_permute as algebra
from experiments.cale import locus_redirect as p
from experiments.cale import readmap_gpu as gpu
from experiments.cale.causal_stats import check


def construct(module, centers, space, record):
    original = module.weight.detach().cpu().contiguous()
    w = original.double()
    check(gpu.fingerprint(original) == record["ABCD"]["edited"], "original")
    operators = algebra.maps(centers, space[0])
    copies = {}
    signatures = {}
    for word in p.MAPS:
        pi = tuple(map("ABCD".index, word))
        changed = [
            algebra.update(w, space[0], operators[pi], right).bfloat16()
            for right in space
        ]
        check(gpu.fingerprint(changed[0]) == record[word]["edited"], "direct map")
        norm = float((changed[0].double() - w).norm())
        for j, d in enumerate(changed[1:]):
            ratio = float((d.double() - w).norm()) / norm
            check(
                abs(ratio - 1) < 0.02
                and abs(ratio - record[word]["controls"][j][0]) < 1e-9,
                "control",
            )
        patch = bytes(
            (changed[0].view(torch.int16) ^ original.view(torch.int16))
            .numpy()
            .tobytes()
        )
        reverse = torch.frombuffer(bytearray(patch), dtype=torch.int16).reshape(
            original.shape
        )
        restored = (changed[0].view(torch.int16) ^ reverse).view(torch.bfloat16)
        check(torch.equal(restored, original), "undo")
        for kind, weight in zip(p.KINDS, [*changed, restored], strict=True):
            tag = word + "." + kind
            model = copy.deepcopy(module)
            model.weight.copy_(weight)
            check(
                model.weight.data_ptr() != module.weight.data_ptr()
                and torch.equal(model.weight.cpu(), weight),
                "copy",
            )
            signatures[tag] = gpu.fingerprint(model.weight)
            copies[tag] = model
    return copies, signatures


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    root = folder.parent
    dest = folder / f"redirect-{job}.json"
    check(
        seed == p.SEED and folder.name == p.PANEL and not dest.exists(), "destination"
    )
    prior = readmap.source(root, seed, job)
    ar = p.arithmetic()
    spaces, digest = gpu.calibrated(root)
    check(digest == algebra.p.FIT, "calibration")
    vectors, _, meta = atlas_calib.inventory(root / "atlas-224")
    check(meta == trio_plan.old.old.previous.inputs()["calibration"], "vectors")
    lm, head, tok = st.load_trunk(packed)
    ids, c = trio_plan.tokens(seed, tok)
    check(c == trio_data.inputs()[str(seed)], "tokens")
    cases = {k: limb_gpu.initial(lm, ids, k) for k in prior["blocks"]}
    branches = {}
    matrices = {}

    def step(i, layer):
        site = i in readmap.SITES
        if site:
            records = ar["sites"][str(i)]["rows"]
            centers = algebra.prototypes(algebra.training(root, i))
            copies, matrices[str(i)] = construct(
                layer.self_attn.v_proj, centers, spaces[i], records
            )
        for k, item in cases.items():
            states, info, prefix, _ = item
            if i < 27:
                if i == 24:
                    x, y = duet_ops.endpoint(
                        layer,
                        info["0"],
                        *duet_probe.labels(states, trio_plan.PAIRS[k % 6], vectors),
                    )
                limb_gpu.step(layer, i, item, None, None, False)
                if i == 24:
                    states.update(l=x, u1=y)
                if i == 26:
                    check(not any(prefix), "prefix")
                    branches[k] = dict.fromkeys(p.TAGS, states)
                continue
            arms = branches[k]
            for tag, z in arms.items():
                if site:
                    module = layer.self_attn.v_proj if tag == "clean" else copies[tag]
                    arms[tag], _ = gpu.advance(layer, info, z, module, False)
                else:
                    arms[tag] = {
                        label: st.forward(layer, limb_gpu.context(info, label), h).cpu()
                        for label, h in z.items()
                    }
            for word in p.MAPS:
                check(
                    all(
                        torch.equal(arms[word + ".restore"][key], h)
                        for key, h in arms["clean"].items()
                    ),
                    "hidden replay",
                )
        if site:
            check(
                gpu.fingerprint(layer.self_attn.v_proj.weight)
                == records["ABCD"]["edited"],
                "live model",
            )

    duet_probe.stream(lm, source, t, step)
    rows = []
    for (k, arms), native in zip(branches.items(), prior["results"], strict=True):
        info = cases[k][1]
        row = {
            tag: {
                label: st.decode(lm, head, h.cuda(), limb_gpu.context(info, label))[0]
                for label, h in z.items()
            }
            for tag, z in arms.items()
        }
        p.validate(row, native["scores"])
        rows.append(row)
    rec = {
        "rules": lab_plan.digest(p.RULES),
        "seed": seed,
        "job": job,
        "source": lab_plan.digest(prior),
        "blocks": prior["blocks"],
        "matrices": matrices,
        "rows": rows,
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("redirect complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, (p.SEED,))
