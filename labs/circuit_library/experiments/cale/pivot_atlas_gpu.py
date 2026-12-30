"""A constant arithmetic grid and held-out transplant at shared expert 39."""

import hashlib
import json
import time
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas as p
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_rescue_gpu as r
from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check

pack = r.pack


class Grid(torch.nn.Module):
    def __init__(self, ex):
        super().__init__()
        self.ex = ex
        self.repeated = False

    def forward(self, x, idx, w):
        check(len(x) == 4096 and idx.shape == w.shape == (4096, 8), "grid dimensions")
        args = tuple(t.unflatten(0, (64, 64)) for t in (x, idx, w))

        def call(j):
            return tally.fixed(self.ex, *(v[j].contiguous() for v in args))

        if not self.repeated:
            return torch.cat([call(j) for j in range(64)])
        for v in args:
            z = pack(v)[:, :, :-1]
            check(z.equal(z[:1].expand_as(z)), "causal prefix moved")
        y = torch.stack([call(j) for j in range(4)]).repeat(16, 1, 1)
        last = tally.fixed(self.ex, *(v[:, -1].contiguous() for v in args))
        check(y[:4, -1].equal(last[:4]), "token packing")
        y[:, -1] = last
        return y.flatten(0, 1)


def capture(layer, stack):
    cache = {}

    def residual(_, args, out):
        cache["state"] = pack(out[1][:, -1]).clone()
        cache["gain"] = pack(out[2][:, -1]).clone()

    def collect(name):
        def read(_, args, out):
            cache[name] = pack(out.reshape(64, 64, -1)[:, -1]).clone()

        return read

    for module, callback in (
        (layer.mlp_hyper_connection, residual),
        (layer.mlp.experts, collect("expert")),
        (layer.mlp.shared_expert_gate, collect("gate")),
        (layer.mlp.shared_expert, collect("shared")),
    ):
        stack.enter_context(module.register_forward_hook(callback))
    return cache


def calibrate(values):
    v = torch.stack([torch.stack(values[c]) for c in p.LETTERS], 1)
    check(v.shape[:3] == (32, 8, 2), "calibration")
    means = v.mean(0)
    centered = means - means.mean(0, keepdim=True)
    norms = centered.norm(dim=-1)
    check((norms > 0).all(), "collapsed code")
    unit = centered / norms.unsqueeze(-1)
    length = norms[:, 0].mean()
    cos = torch.einsum("ick,jck->cij", unit, unit)
    return (
        unit,
        length,
        {
            "input": r.g.digest(v.contiguous()),
            "unit": r.g.digest(unit.contiguous()),
            "norms": norms.tolist(),
            "length": float(length),
            "cos": cos.tolist(),
        },
    )


def remove(shared, direction):
    projection = ((shared[1].float() - shared[0].float()) * direction).sum(
        -1, keepdim=True
    )
    return (shared[1].float() - projection * direction).to(shared.dtype), projection[
        :, 0
    ]


def inject(origin, directions, length):
    """Search a scalar on the original ray. BF16 rounding makes its length a staircase."""
    x = origin.float()
    delta = directions * length[..., None]
    original = (x + delta).to(origin.dtype)

    def size(y):
        return (y.float() - x).norm(dim=-1)

    raw = size(original)
    best = original
    err = (raw - length).abs()
    low = torch.zeros_like(raw)
    high = torch.full_like(raw, 2)
    chosen = torch.ones_like(raw)
    for _ in range(18):
        scale = (low + high) * 0.5
        candidate = (x + delta * scale[..., None]).to(origin.dtype)
        measured = size(candidate)
        diff = (measured - length).abs()
        take = diff < err
        chosen = torch.where(take, scale, chosen)
        best = torch.where(take[..., None], candidate, best)
        err = torch.minimum(err, diff)
        low = torch.where(measured < length, scale, low)
        high = torch.where(measured >= length, scale, high)
    lengths = size(best)
    cos = ((best.float() - x) * directions).sum(-1) / lengths.clamp_min(1e-20)
    check(best.equal((x + delta * chosen[..., None]).to(origin.dtype)), "dose replay")
    return best, {
        "lengths": lengths.tolist(),
        "unadjusted": raw.tolist(),
        "cos": cos.tolist(),
        "scale": chosen.tolist(),
    }


def transplant(cache, reference, unit, length):
    # The clean and edited backgrounds differ. Replace only the shared vector.
    z = cache["shared"]
    changes = z[1:3].float() - z[0].float()
    sizes = changes.norm(dim=-1)
    check((sizes > 0).all(), "zero local direction")
    local, local_report = inject(z[0], changes[1] / sizes[1, :, None], sizes[0])
    local_stats = torch.stack(
        (sizes[0], sizes[1], (local.float() - z[0].float()).norm(dim=-1)), 1
    )
    target, ctrl = unit.unbind(1)
    cut, proj = remove(z, target)
    cut_ctrl, proj_ctrl = remove(z, ctrl)
    add, measured = inject(z[0], torch.stack([target, ctrl, -target]), length)
    vectors = torch.stack(
        [
            z[0],
            z[1],
            z[0],
            z[2],
            z[0],
            z[12],
            z[0],
            z[1],
            local,
            *add.unbind(0),
            cut,
            cut_ctrl,
            cut.clone(),
            add[0].clone(),
        ]
    )
    # Undo each deliberate replacement before the final readout in the last two slots.
    vectors[14].copy_(z[1])
    vectors[15].copy_(z[0])
    rows = [0, 1, 1, 2, 2, 12, 12, 0, 0, 0, 0, 0, 1, 1, 1, 0]
    write = cache["expert"][rows] + torch.sigmoid(cache["gate"][rows]) * vectors
    gain = cache["gain"][rows]
    y = cache["state"][rows] + (write[:, :, :, None] * gain[:, :, None, :]).transpose(
        -1, -2
    ).flatten(-2)
    check(
        y[[0, 1, 2, 3, 5, 14, 15]].equal(reference[[0, 1, 11, 2, 12, 14, 15]]),
        "39 replay",
    )
    return y.flatten(0, 1), {
        "local": local_stats.tolist(),
        "local_report": local_report,
        **measured,
        "projection": torch.stack([proj, proj_ctrl]).tolist(),
    }


def answer(lm, head, b, final):
    return base.output(lm, head, final[:, None], {"last": torch.zeros_like(b["last"])})


def initial(lm, seq, words):
    b = base.batch(lm, [seq[w] for w in words])
    return b, b.pop("initial").cpu()


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"atlas-{job}.json"
    check(not path.exists() and dest.name == "pivot-376", "output")
    meta = p.spec()
    check(meta == preflight.read(p.ROOT / "pivot-atlas-inputs.json"), "input")
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(
        len(lm.layers) == 40
        and hashlib.sha256(idx.read_bytes()).hexdigest() == meta["index"],
        "checkpoint",
    )
    index = preflight.check_index(preflight.read(idx))
    groups = p.layout(job)
    words = [w for q in groups for w in q]
    seq = p.S.encode(tok, sorted(set(words)))
    assigned = p.assigned(job)
    batches = []
    for j in range(0, len(words), 64):
        batch = words[j : j + 64]
        batches.append(
            [initial(lm, seq, q) for q in (batch, batch[-17:] + batch[:-17])]
        )
    rec = r.prior.prior.Recorder()
    checkpoint = {}
    natural, records, trials = [], [], []
    values = {k: [] for k in p.LETTERS}
    code = None
    tick = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = Grid(st.raw_experts(source, index, i))
        if i == 34:
            rec.freeze(i, layer, source, index, checkpoint)
        for number, pair in enumerate(batches):
            y = [st.forward(layer, b, h) for b, h in pair]
            check(y[0].roll(17, 0).equal(y[1]), "permutation changed grid")
            if i == 39:
                scores = [
                    base.output(lm, head, u, b)
                    for u, (b, _) in zip(y, pair, strict=True)
                ]
                check(
                    all(
                        v[-17:] + v[:-17] == scores[1][k] for k, v in scores[0].items()
                    ),
                    "score order",
                )
                natural.append(scores[0])
            for j, u in enumerate(y):
                pair[j] = (pair[j][0], u.cpu())
            if i == 33:
                for t in range(16):
                    offset = 16 * number + t
                    sl = slice(4 * t, 4 * t + 4)
                    state = r.store_state(y[0][sl].repeat(16, 1, 1))
                    b = base.batch(lm, [seq[w] for w in groups[offset]] * 16)
                    del b["initial"]
                    for shift in (1, 2, 3):
                        trials.append(
                            [
                                offset,
                                b,
                                state,
                                {"item": assigned[offset], "shift": shift},
                            ]
                        )
            del y, u
        if i >= 34:
            layer.mlp.experts.repeated = True
            for trial in trials:
                offset, b, state, row = trial
                x = r.expand_state(state, "cuda")
                with ExitStack() as stack:
                    if i == 39:
                        cache = capture(layer, stack)
                    result = r.layer_step(layer, b, x, i, row["shift"], rec, row)
                if i < 39:
                    trial[2] = r.store_state(result)
                else:
                    row["scores"] = base.output(lm, head, result, b)
                    r.verify_scores(row["scores"])
                    ends = [w[-1] for w in groups[offset]]
                    if row["item"] < 96:
                        check(code is None and ends[0] == "N", "calibration boundary")
                        letter = ends[row["shift"]]
                        shared = cache["shared"][:, 0].float()
                        if letter in p.LETTERS:
                            values[letter].append(shared[1:3] - shared[:1])
                    else:
                        if code is None:
                            unit, length, code = calibrate(values)
                        donors = [
                            p.LETTERS.index(ends[(k + row["shift"]) % 4])
                            for k in range(4)
                        ]
                        final, stats = transplant(
                            cache, pack(result[:, -1]), unit[donors], length
                        )
                        row["readout"] = answer(lm, head, b, final)
                        row["stats"] = stats
                    records.append(row)
                    trial[2] = None
                del x, result
            print(
                "trial layer",
                i,
                len(trials),
                round(time.monotonic() - tick, 1),
                flush=True,
            )
        st.release(layer)
        st.progress(i, tick)
    out = {
        "dose_rule": lab_plan.digest(p.DOSE),
        "local_rule": lab_plan.digest(p.LOCAL_DOSE),
        "meta": meta,
        "job": job,
        "assigned": assigned,
        "tokens": lab_plan.digest(seq),
        "permutation_layers": 40,
        "checkpoint": checkpoint,
        "code": code,
        "natural": natural,
        "records": records,
    }
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
