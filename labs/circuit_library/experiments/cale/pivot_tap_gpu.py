"""Apply reversible V-only causal-filter edits at all positions in each late reader."""

import copy
import sys
from functools import partial
from unittest.mock import patch

import torch

from experiments.cale import pack_model, preflight
from experiments.cale import pivot_rank_gpu as previous
from experiments.cale import pivot_tap as p
from experiments.cale.causal_stats import check

r, pack, digest = previous.r, previous.pack, previous.digest
ROWS = {e: [p.I[e + "." + k] for k in p.BACKGROUNDS] for e in p.EDITS}
TARGET = [p.I[k] for k in p.BACKGROUNDS]


def bank(op, start, checkpoint):
    w = op.weight
    check(
        w.dtype == torch.bfloat16
        and w.shape == (op.groups, 1, 4)
        and w.equal(checkpoint)
        and 0 < start < len(w)
        and op.bias is None,
        "filter identity",
    )
    base = w[start:, 0]
    loss = -base[:, 2].float()
    z = loss.view(-1, 2)
    rotation = torch.stack((-z[:, 1], z[:, 0]), -1).flatten()
    variants = {}
    info = {"base": digest(w)}
    for edit in p.EDITS:
        conv = copy.deepcopy(variants["lag1"] if edit == "restore" else op)
        v = conv.weight[start:, 0]
        if edit in p.ZERO:
            column = 3 - int(edit[-1])
            v[:, column] = 0
        elif edit == "restore":
            column = 2
            v[:, column] = checkpoint[start:, 0, column]
        else:
            column = 2 if edit == "rotate" else 3 - int(edit[-1])
            delta = rotation if edit == "rotate" else loss
            v[:, column] = (v[:, column].float() + delta).to(w.dtype)
        other = [i for i in range(4) if i != column]
        check(
            conv.weight[:start].equal(w[:start]) and v[:, other].equal(base[:, other]),
            "collateral coefficients",
        )
        variants[edit] = conv
        if edit == "restore":
            check(conv.weight.equal(w), "incomplete tap recovery")
            info[edit] = digest(conv.weight)
            continue
        actual = v[:, column].float() - base[:, column].float()
        size = actual.norm()
        check(float(size) > 0, "empty filter edit")
        info[edit] = {
            "digest": digest(conv.weight),
            "column": column,
            "size": float(size),
            "cos": float(actual @ loss / (size * loss.norm())) if column == 2 else 0.0,
            "changed": int(actual.count_nonzero()),
        }
    return variants, info


def boundary(h, e, i):
    if i < 24:
        r.previous.boundary(h, e, i, "tap")
        return
    if i <= 31:
        h[:16] = r.g.engine.anchor.mix(h[:16], i, e)
    z = pack(h)
    if i == 31:
        original = z[TARGET]
        for rows in ROWS.values():
            z[rows] = original
            check(z[rows].equal(original), "unequal start")
    if i >= 31:
        check(z[ROWS["restore"]].equal(z[TARGET]), "restore state")


def diagnostic(y, start):
    z = pack(y)
    v = z.clone()
    v[0, :, start:, -3] = z[0, :, start:, -3].flip(0)
    v[8, :, start:, -3] = z[9, :, start:, -3]
    check(
        v[:, :, :start].equal(z[:, :, :start])
        and v[:, :, :, :-3].equal(z[:, :, :, :-3])
        and v[:, :, :, -2:].equal(z[:, :, :, -2:]),
        "diagnostic changed extra sites",
    )
    return v.flatten(0, 1)


def apply(op, variants, start, y, run):
    raw = pack(run(op, y))
    out = raw.clone()
    perturbed = diagnostic(y, start)
    sites = [0, 8]

    def probe(kernel):
        return pack(run(kernel, perturbed))[sites, :, start:, -2]

    clean = probe(op)
    response = (clean.float() - raw[sites, :, start:, -2].float()).norm(dim=-1)
    norms = []
    for edit, rows in ROWS.items():
        kernel = variants[edit]
        changed = pack(run(kernel, y))
        check(changed[:, :, :start].equal(raw[:, :, :start]), "changed QK")
        if edit == "restore":
            check(changed.equal(raw) and probe(kernel).equal(clean), "restore filter")
        if edit == "lag1":
            check(
                probe(kernel).equal(changed[sites, :, start:, -2]),
                "lag-one transmission",
            )
        out[rows] = changed[rows]
        diff = changed[rows, :, start:].float() - raw[rows, :, start:].float()
        norms.append(diff.flatten(-2).norm(dim=-1))
    check(out[list(p.REF)].equal(raw[list(p.REF)]), "changed reference")
    return out.flatten(0, 1), torch.stack(norms), response


def receive(layer, b, h, e, i, group, audit, *, source, index, cache):
    op = layer.linear_attn
    start = 2 * op.key_dim
    check(
        i in p.LINEAR
        and op.conv_kernel_size == 4
        and op.value_dim + start == op.conv1d.groups,
        "filter site",
    )
    if i not in cache:
        cache.clear()
        name = f"model.language_model.layers.{i}.linear_attn.conv1d.weight"
        checkpoint = pack_model.tensor(source, index, name).to(op.conv1d.weight.device)
        cache[i], meta = bank(op.conv1d, start, checkpoint)
        audit.setdefault("weights", []).append([i, meta])
    owner = sys.modules[type(op).__module__]
    conv = owner.causal_conv1d_forward
    seen = []

    def change(module, y, *a, **kw):
        check(
            not seen and module is op.conv1d and a[0] is None and y.shape[-1] == e + 18,
            "unexpected call",
        )
        seen.append(i)

        def run(kernel, src):
            return conv(kernel, src, *a, **kw)

        result, damage, effect = apply(module, cache[i], start, y, run)
        audit["reads"].append([i, damage.cpu().tolist(), effect.cpu().tolist()])
        return result

    with patch.object(owner, "causal_conv1d_forward", change):
        out = r.previous.st.forward(layer, b, h)
    check(seen == [i], "missing filter")
    return out


def run(dest, packed, source, folder, job):
    study = p.Study()
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    r.g.drive(
        dest,
        packed,
        source,
        job,
        study,
        study.key,
        r.g.schedule,
        r.send,
        boundary,
        reader=partial(receive, source=source, index=index, cache={}),
    )


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
