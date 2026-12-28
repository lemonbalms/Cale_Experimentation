"""Collect routed activations by replaying practice tokens, with no answer-key inputs."""

from functools import partial

import numpy as np
import torch

from experiments.cale import full, preflight, protocol, wsp_plan


def route_moments(shape, start, end, z, ordered, perm, weights):
    """Undo grouped routing order for token ranges. Include the routing coefficient."""
    positions = perm // weights.shape[1]
    selected = positions >= start
    expert = ordered[selected].long()
    vals = z[selected].float() * weights.flatten()[perm[selected], None].float()
    n = weights.shape[0]

    def pool(v):
        return vals.new_zeros(shape).index_add_(0, expert, v).cpu().numpy()

    return pool(vals.square()) / (n - start), pool(
        vals * (positions[selected, None] >= end)
    ) / (n - end)


def replay(w, prompt, gen, close):
    if not gen or len(prompt) + len(gen) <= 32:
        raise ValueError("short prefill")
    response = len(prompt) + (
        gen.index(close) + 1 if close in gen else max(0, len(gen) - 32)
    )
    ids = torch.tensor([prompt + gen], device=w.device)
    energy, signed = [np.zeros(protocol.SHAPE, np.float32) for _ in range(2)]
    seen = set()

    def record(layer, z, ordered, perm, weights):
        if layer in seen or weights.shape[0] != ids.shape[1]:
            raise ValueError("wrong replay shape")
        seen.add(layer)
        energy[layer], signed[layer] = route_moments(
            protocol.SHAPE[1:],
            len(prompt),
            min(response, ids.shape[1] - 1),
            z,
            ordered,
            perm,
            weights,
        )

    try:
        for i, m in enumerate(w.layers):
            m.meter = partial(record, i)
        w.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
    finally:
        for m in w.layers:
            m.meter = None
    if len(seen) != len(w.layers) or not all(
        np.isfinite(v).all() for v in (energy, signed)
    ):
        raise ValueError("missing or nonfinite activation")
    return energy, signed


def divergence(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def branch(w, prompt, a, b):
    # Replay the common prefix and score both possible continuations at its first fork.
    i = divergence(a, b)
    ids = torch.tensor([prompt + a[:i]], device=w.device)
    w.reserve("observe", "branch", 1)
    logits = (
        w.model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            logits_to_keep=1,
        )
        .logits[0, -1]
        .float()
    )

    def rank(v):
        token = v[i] if i < len(v) else w.stops[0]
        return int((logits > logits[token]).sum()) + 1

    return {
        "shared": i,
        "natural_rank": rank(a),
        "brief_rank": rank(b),
        "natural_remaining": len(a) - i,
        "brief_remaining": len(b) - i,
    }


def observe(w, rows):
    folder = w.root / "observe"
    natural, brief = [
        preflight.read(folder / (name + ".json"))["samples"]
        for name in ("natural", "short")
    ]
    close = w.tok.encode("</think>", add_special_tokens=False)[0]
    delta = np.zeros(protocol.SHAPE, np.float32)
    seen = {}
    pairs = []
    for group in wsp_plan.DOMAINS:
        indices = [i for i, r in enumerate(rows) if r["split"] == group]
        score = np.zeros_like(delta)
        for i in indices:
            prompt = preflight.encode(w.tok, rows[i]["prompt"])
            for name, seq in [("natural", natural[i]), ("brief", brief[i])]:
                if name == "brief" and group != "math":
                    continue
                label = "trace-" + name + "-" + rows[i]["id"]
                path = folder / (label + ".npz")
                if not path.exists():
                    w.reserve("observe", label, 1)
                    e, s = replay(w, prompt, seq, close)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, e=e, s=s)
                    tmp.replace(path)
                with np.load(path, allow_pickle=False) as data:
                    if name == "natural":
                        score += data["e"] / len(indices)
                    if group == "math":
                        delta += data["s"] * (
                            (1 if name == "natural" else -1) / len(indices)
                        )
            if group == "math" and natural[i] != brief[i]:
                pairs.append((prompt, natural[i], brief[i]))
        np.save(folder / (group + ".npy"), score, allow_pickle=False)
        seen[group] = int(np.count_nonzero(score))
        print("observed", group, seen[group], flush=True)
    if not pairs or not np.any(delta):
        raise ValueError("no measurable difference")
    np.save(folder / "contrast.npy", delta, allow_pickle=False)
    detail = folder / "branches.json"
    if not detail.exists():
        pair = max(pairs, key=lambda p: len(p[1]) - len(p[2]))
        full.dump(
            detail,
            {"touched": seen, "different_pairs": len(pairs), "fork": branch(w, *pair)},
        )
    print("BRANCH", preflight.read(detail), flush=True)
