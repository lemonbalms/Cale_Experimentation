"""Project only the sealed, natural head states on CPU, before looking at labels."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_coding as design
from experiments.cale import pivot_concord_verify as verify
from experiments.cale import pivot_concord_weights as w
from experiments.cale.causal_stats import check

base = w.base
pre = base.pre


def bound_parts(rebuilt, saved):
    # A separate BLAS invocation can change the low bits of singular vectors.
    # Check the induced operators. Use the exact intervention pack for every read.
    out = {}
    for k, q in rebuilt.items():
        b = saved[k]
        check(
            b.shape == q.shape
            and b.dtype == q.dtype
            and torch.allclose(b @ b.T, q @ q.T, atol=1e-11, rtol=0),
            "different principal subspace",
        )
        out[k] = b
    return out


def operators(weight, letters, saved):
    vocab = letters[:26].double()
    vocab -= vocab.mean(0)
    seven, six = [weight.index_select(1, base.columns([h])).double() for h in p.HEADS]
    u, v = [w.old.basis(letters[:26].double(), op) for op in (seven, six)]
    rebuilt, spectrum = w.split(u, v)
    parts = bound_parts(rebuilt, saved)
    a, b = vocab @ seven, vocab @ six
    check(
        torch.allclose(a @ u @ u.T, a, atol=1e-10, rtol=0)
        and torch.allclose(b @ v @ v.T, b, atol=1e-10, rtol=0),
        "complete vocabulary span",
    )
    near, far = [a @ parts[k] @ parts[k].T for k in ("near", "far")]
    # The omitted middle singular direction must account for the entire remainder.
    z = torch.linalg.svd(u.T @ v).U[:, p.SPLIT]
    axis = u @ z
    middle = (a @ axis)[:, None] * axis
    check(
        torch.allclose(near + middle + far, a, rtol=0, atol=1e-10),
        "single middle direction",
    )
    return (a, b, near, far, middle), parts, spectrum


def project(x, maps):
    a, b, near, far, middle = maps
    left, right = [x.index_select(1, base.columns([h])).double() for h in p.HEADS]
    seven, six = left @ a.T, right @ b.T
    hi, lo = left @ near.T, left @ far.T
    check(
        torch.allclose(seven, hi + lo + left @ middle.T, rtol=0, atol=1e-8),
        "band reads",
    )
    result = torch.stack([seven, six, seven + six, hi, lo], dim=1)
    check(
        result.shape == (64, 5, 26)
        and torch.isfinite(result).all()
        and result.sum(2).abs().max() < 1e-7,
        "centered scores",
    )
    return result


def run(source, folder, root=p.ROOT):
    idx = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    op = pre.port.pack_model.tensor(
        source, idx, preflight.PREFIX + "35.self_attn.o_proj.weight"
    )
    letters = w.old.source_rows(source)
    saved = load_file(folder / "concord-0.safetensors")
    maps, parts, spectrum = operators(op, letters, saved)
    doc = {
        "plan": lab_plan.digest(design.PLAN),
        "spec": p.spec(),
        "letters": w.sha(letters),
        "projection": w.sha(op),
        "spectrum": spectrum,
        "pieces": {},
        "prefix": {},
        "jobs": [],
    }
    for j in range(3):
        path = root / "pivot-673" / f"prefix-{j}.json"
        m = preflight.read(path)
        check(
            m["spec"] == p.spec()
            and m["tokens"] == verify.TOKENS[j]
            and m["job"] == j
            and m["projection"] == doc["projection"]
            and len(m["rows"]) == p.CELLS,
            "sealed inputs",
        )
        saved = load_file(folder / f"concord-{j}.safetensors")
        check(
            all(saved[k].equal(q) for k, q in parts.items())
            and all(
                saved[f"original{h}"].equal(op.index_select(1, base.columns([h])))
                for h in p.HEADS
            ),
            "same operator pack",
        )
        digests = {k: w.sha(v) for k, v in saved.items()}
        if not j:
            doc["pieces"] = digests
        check(digests == doc["pieces"], "same coordinates")
        doc["prefix"][path.name] = pre.sha(path)
        scores = []
        for i, seal in enumerate(m["rows"]):
            x = pre.restore(folder, j, i, seal)
            scores.append(project(x["heads"], maps).tolist())
        doc["jobs"].append(scores)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    path = p.ROOT / "pivot-673/natural.json"
    check(not path.exists(), "new output")
    data = run(*map(Path, sys.argv[1:]))
    full.atomic(
        path,
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
    )
    print(len(data["jobs"]) * p.CELLS * 64, "unchanged inputs", pre.sha(path))
