"""Dense, fully resident Qwen3 cross-check for open generation and MC specificity."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.cale import causal_masks as cm
from experiments.cale import causal_plan as p
from experiments.cale import full, lab_plan, preflight, study_router


def patch(m, index):
    if tuple(index.shape) != (28, 6144) or index.dtype != bool:
        raise ValueError("invalid dense treatment")
    for layer, mask in zip(m.model.layers, index, strict=True):
        w = layer.mlp.down_proj.weight
        w[:, torch.as_tensor(mask, device=w.device)] = 0


def intervene(m, root, name):
    with np.load(root / "dense.npz", allow_pickle=False) as f:
        mask = f[name]
    if cm.hashmask(mask) != preflight.read(root / "dense-plan.json")["sha"][name]:
        raise ValueError("invalid intervention")
    with torch.no_grad():
        patch(m, mask)


def experiment(root, assets):
    m, t = study_router.dense(assets)
    m.requires_grad_(False)
    tokens = [t.encode(v, add_special_tokens=False)[0] for v in "ABCD"]

    def batch(rows):
        texts = [study_router.q3_prompt(t, lab_plan.text(r)) for r in rows]
        return t(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
            "cuda"
        )

    def model(x):
        return m(**x, use_cache=False, logits_to_keep=1).logits[:, 0, tokens].float()

    train = p.rows(root, "train")
    traces = {}
    for domain in p.GROUPS:
        subset = [r for r in train if r["group"] == domain]
        collectors = torch.zeros((28, 3, 6144), device="cuda")
        for i in (0, 12):
            b = subset[i : i + 12]
            x = batch(b)
            act = []

            def capture(module, inputs, buffer=act):
                buffer.append(inputs[0])

            handles = [
                layer.mlp.down_proj.register_forward_pre_hook(capture)
                for layer in m.model.layers
            ]
            try:
                h = m.get_input_embeddings()(x.input_ids).detach().requires_grad_()
                logits = model({"inputs_embeds": h, "attention_mask": x.attention_mask})
                gold = torch.tensor([r["gold"] for r in b], device="cuda")
                margin = (4 * logits[torch.arange(len(b)), gold] - logits.sum(1)) / 3
                grads = torch.autograd.grad(margin.sum(), act)
                with torch.no_grad():
                    valid = x.attention_mask.float()
                    valid = valid / valid.sum(1, keepdim=True)
                    for j, (z, g) in enumerate(zip(act, grads, strict=True)):
                        signed = z.float() * g.float()
                        collectors[j, 0] += (
                            z.float().square() * valid.unsqueeze(-1)
                        ).sum((0, 1))
                        collectors[j, 1] += signed.sum((0, 1))
                        collectors[j, 2] += signed.abs().sum((0, 1))
            finally:
                for hook in handles:
                    hook.remove()
        traces[domain] = collectors.cpu().numpy() / len(subset)
        print("trace", domain, flush=True)
    selection = []
    for layer in range(28):
        scores = cm.specificity(
            {k: v[layer] for k, v in traces.items()}, np.ones(6144), "math", "gradient"
        )
        selection.append(cm.best(scores, 96))
    target = np.stack(selection)
    masks = {"q3-target": target, "q3-random": cm.shuffle(target, p.SEEDS[0])}
    meta = {
        "channels": int(target.sum()),
        "domain": "math",
        "rule": "top 96 gradient-specific rows per layer, zero down projection columns",
        "random_seed": p.SEEDS[0],
        "sha": {k: cm.hashmask(v) for k, v in masks.items()},
    }
    path = root / "dense-plan.json"
    if path.exists() and preflight.read(path) != meta:
        raise ValueError("changed dense experiment")
    np.savez(root / "dense.npz", **masks)
    full.dump(path, meta)
    rows = p.rows(root, "a+b")
    results = {}
    with torch.no_grad():
        for name, mask in [("q3", None), *masks.items(), ("restore", None)]:
            store = []
            if mask is not None:
                for layer, part in zip(m.model.layers, mask, strict=True):
                    w = layer.mlp.down_proj.weight
                    ix = torch.as_tensor(part, device="cuda")
                    store.append((w, ix, w[:, ix].clone()))
                patch(m, mask)
            try:
                answers = {}
                for i in range(0, len(rows), 24):
                    b = rows[i : i + 24]
                    scores = model(batch(b))
                    answers.update(
                        zip([r["id"] for r in b], scores.tolist(), strict=True)
                    )
                results[name] = answers
            finally:
                for w, ix, prev in store:
                    w[:, ix] = prev
            print(
                name,
                {k: v["acc"] for k, v in cm.by_group(rows, answers).items()},
                flush=True,
            )
    if results["q3"] != results["restore"]:
        raise ValueError("restoration mismatch")
    full.dump(
        root / "dense.json",
        {"plan": meta, "panel": lab_plan.digest(rows), "results": results},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("assets", type=Path)
    experiment(**vars(a.parse_args()))
