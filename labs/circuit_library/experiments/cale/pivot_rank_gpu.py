"""Apply per-layer rank-one edits to copies of the original QKV matrices."""

import hashlib
from functools import partial

import numpy as np
import torch

from experiments.cale import pack_model, preflight
from experiments.cale import pivot_content_gpu as c
from experiments.cale import pivot_rank as p
from experiments.cale.causal_stats import check

r, pack, I = c.r, c.pack, p.I
EDITS = tuple((axis, edit) for axis in p.AXES for edit in p.EDITS)
ROWS = {pair: [I[".".join((*pair, tag))] for tag in p.BACKGROUNDS] for pair in EDITS}


def digest(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def axes(folder):
    arrays = []
    hashes = []
    for job in range(3):
        path = folder / f"directions-{job}.npy"
        x = np.load(path, allow_pickle=False)
        check(
            x.ndim == 3
            and x.shape[:2] == (6, 2)
            and x.dtype == np.float64
            and np.isfinite(x).all(),
            "calibration format",
        )
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        arrays.append(torch.from_numpy(x))
    total = sum(arrays)
    norm = total.norm(dim=-1, keepdim=True)
    check(bool((norm > 0).all()), "empty direction")
    return total / norm, hashes


def variants(original, restored, start, directions):
    check(
        original.equal(restored)
        and original.dtype == restored.dtype == torch.bfloat16
        and directions.shape == (2, original.shape[-1])
        and 0 < start < original.shape[0],
        "checkpoint mismatch",
    )
    base = original[start:].double()
    tables = {}
    info = {"base": digest(original), "axis_cos": float(directions[0] @ directions[1])}
    for name, u in zip(p.AXES, directions, strict=True):
        pairs = u.view(-1, 2)
        v = torch.stack((-pairs[:, 1], pairs[:, 0]), dim=-1).flatten()
        check(abs(float(u.norm()) - 1) < 1e-10 and abs(float(u @ v)) < 1e-10, "axis")
        response = base @ u
        magnitude = response.norm()
        check(float(magnitude) > 0, "dead weights")
        record = {"axis": digest(u), "signal": float(magnitude)}
        for edit, w in (("remove", -u), ("plus", v), ("minus", -v)):
            mat = original.clone()
            mat[start:] = (base + response[:, None] * w[None, :]).to(original.dtype)
            delta = mat[start:].double() - base
            check(mat[:start].equal(original[:start]), "changed query/key")
            size = delta.norm()
            residual = mat[start:].double() @ u
            if edit == "remove":
                deletion = delta
            else:
                residual = residual - response
            record[edit] = {
                "matrix": digest(mat),
                "size": float(size),
                "cos": float((delta * deletion).sum() / (size * deletion.norm())),
                "relative_error": float(residual.norm() / magnitude),
            }
            tables[name, edit] = mat
        # Copy the checkpoint rows back into the actual deleted matrix clone.
        repaired = tables[name, "remove"].clone()
        repaired[start:] = restored[start:]
        check(repaired.equal(original), "repair weight")
        tables[name, "restore"] = repaired
        record["restore"] = digest(repaired)
        info[name] = record
    return tables, info


def boundary(h, e, i):
    if i < 24:
        r.previous.boundary(h, e, i, "vrank")
        return
    if i <= 31:
        h[:16] = r.g.engine.anchor.mix(h[:16], i, e)
    z = pack(h)
    if i == 31:
        ref = z[[I[tag] for tag in p.BACKGROUNDS]]
        for ids in ROWS.values():
            z[ids] = ref
            check(z[ids].equal(ref), "unequal start")
    if i >= 31:
        for left, right in p.REPLAYS:
            check(z[I[left]].equal(z[I[right]]), "weight restore state")


def project(x, y, bank, start):
    a = pack(y)
    out = a.clone()
    damage = []
    for (axis, edit), ids in ROWS.items():
        # Same batch shape and BF16 operation as the packed forward.
        full = pack(torch.nn.functional.linear(x, bank[axis, edit]))
        check(full[:, :, :, :start].equal(a[:, :, :, :start]), "QK projection changed")
        if edit == "restore":
            check(full.equal(a), "reloaded projection mismatch")
        out[ids] = full[ids]
        damage.append(
            (full[ids, :, -3, start:].float() - a[ids, :, -3, start:].float()).norm(
                dim=-1
            )
        )
    check(out[list(p.REF)].equal(a[list(p.REF)]), "reference moved")
    return out.flatten(0, 1), torch.stack(damage)


def receive(layer, b, h, e, i, group, audit, *, source, index, cache, dirs, hashes):
    mod = layer.linear_attn
    start = 2 * mod.key_dim
    weight = mod.in_proj_qkv.weight
    check(
        layer.layer_type == "linear_attention"
        and mod.in_proj_qkv.bias is None
        and start + mod.value_dim == weight.shape[0],
        "QKV",
    )
    if i not in cache:
        cache.clear()
        key = f"model.language_model.layers.{i}.linear_attn.in_proj_qkv.weight"
        checkpoint = pack_model.tensor(source, index, key).to(weight.device)
        bank, report = variants(
            weight, checkpoint, start, dirs[p.ctl.LINEAR.index(i)].to(weight.device)
        )
        cache[i] = (bank, report)
        audit.setdefault("weights", []).append([i, report])
        if i == p.ctl.LINEAR[0]:
            audit["calibration"] = hashes
    calls = []

    def edit(module, inputs, y):
        check(
            not calls and len(inputs) == 1 and inputs[0].shape[:2] == (64, e + 18),
            "projection call",
        )
        calls.append(i)
        output, damage = project(inputs[0], y, cache[i][0], start)
        audit["reads"].append([i, damage.cpu().tolist()])
        return output

    handle = mod.in_proj_qkv.register_forward_hook(edit)
    try:
        out = r.previous.st.forward(layer, b, h)
        check(calls == [i], "missing projection")
        return out
    finally:
        handle.remove()


def run(dest, packed, source, folder, job):
    study = p.Study()
    dirs, hashes = axes(folder)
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
        reader=partial(
            receive, source=source, index=index, cache={}, dirs=dirs, hashes=hashes
        ),
    )


if __name__ == "__main__":
    run(**vars(r.g.engine.base.cli().parse_args()))
