"""Replay both frozen bank signals, varying one path and the final precision."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper_replay as old
from experiments.cale import pivot_caraway as p
from experiments.cale import pivot_chervil_reader as reader
from experiments.cale import pivot_chervil_replay as prior
from experiments.cale.causal_stats import check

a, port, s, r, f, m, sha = old.a, old.port, old.s, old.r, old.f, old.m, old.sha
IDS = list(p.GROUPS[0])


def realize(base, points, bases):
    # Keep individual path norms. Match bank B to D after quantization.
    q = bases[0][2]
    origin = base.double()
    plan = points @ q
    matched = (origin + plan).to(base.dtype)
    if len(points) == 2:
        matched[1] = a.axes.match(origin, plan, base.dtype)[1]
    delta = matched.double() - origin
    l, h = plan.chunk(2, dim=-1)
    rot = torch.cat((h, -l), dim=-1)
    arms = a.axes.match(
        origin,
        torch.stack([delta, rot, -rot, points @ bases[1][2], points @ bases[2][2]]),
        base.dtype,
    )
    check(arms[0].equal(matched), "rounded treatment")
    x = (arms.double() - origin).permute(1, 2, 0, 3)
    g = x @ x.transpose(-1, -2)
    fidelity = torch.stack(
        [
            (plan * delta).sum(-1),
            plan.square().sum(-1),
            (delta @ q.T - points).square().sum(-1),
        ],
        -1,
    )
    return arms, [
        {
            "gram": g[:, z::4].sum(1).tolist(),
            "actual": fidelity[:, z::4].sum(1).tolist(),
        }
        for z in range(4)
    ]


def read_state(folder, record, job, i, device):
    path = folder / f"bounds-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["sealed"], "sealed states")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i)[job::3] for w in pair]
    check(tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq], "pair alignment")
    states = {k: {v: x[k + "/" + v] for v in s.KEEP} for k in ("ref", "rest")}
    return tokens, states


def score_frame(
    h, bases, restore, states, truth, lm, head, bank, feature, previous=None
):
    ref = states["ref"]

    def packed(y):
        return m.vocab.pack(y, truth)

    def score(mid):
        hidden = r.old.mix(ref, r.old.project(h.down_proj, mid), ref)
        x = lm.hyper_connection_mixer(hidden[:, None])[:, 0]
        y = m.vocab.raw(head, x)
        check(
            y.dtype == torch.bfloat16
            and head.bias is None
            and head.weight.dtype == torch.bfloat16,
            "BF16 readout",
        )
        exact = dot(x, head.weight[33])
        return packed(y), exact.tolist()

    logits = {k: f.raw(lm, head, row["final"]) for k, row in states.items()}

    def verify():
        for k, row in states.items():
            shared = r.shared(h, row)
            result = r.old.mix(row, shared, row)
            check(
                result.equal(row["final"])
                and shared.equal(row["shared"])
                and f.raw(lm, head, result).equal(logits[k]),
                "all logits and states",
            )

    verify()
    native = packed(logits["ref"])
    x = ref["x"].cpu()
    pred = reader.predict(x, *feature)[:, 0]
    projection = x.double() @ feature[0].double().T
    imposed, geo = realize(ref["x"], bank[:, None].expand(-1, len(truth), -1), bases)
    out = {
        "baseline": native,
        "liveR": packed(logits["rest"]),
        "host": geo,
        "prediction": pred.tolist(),
        "projection": projection.tolist(),
        "arms": [],
        "high": [],
        "products": {},
    }
    for j, trial in enumerate(imposed):
        if previous is not None and j:
            break
        arm, high = {}, {}
        for k, graft in zip("DB", trial, strict=True):
            shifted = s.factors(h, graft)[2]
            if j == 0:
                out["products"][k] = shifted[:, IDS].tolist()
            for name, mid in patches(ref["mid"], shifted).items():
                if previous is not None and name == "full":
                    continue
                arm[name + k], high[name + k] = score(mid)
                if previous is not None:
                    check(
                        arm[name + k] == previous["arms"][0][name + k],
                        "exact 585 intervention",
                    )
        out["arms"].append(arm)
        out["high"].append(high)
    restore()
    verify()
    if previous is not None:
        check(
            native == previous["baseline"]
            and pred.tolist() == [v[0] for v in previous["prediction"]],
            "old source",
        )
        return out["high"][0]
    return out


def patches(base, shifted):
    return {
        "HH": f.switch(base, shifted, IDS),
        "HZ": f.switch(base, shifted, IDS[:1]),
        "ZH": f.switch(base, shifted, IDS[1:]),
        "full": shifted,
    }


def dot(x, b):
    return (x.double() * b.double()).sum(-1)


def redo(folder, job, h, bases, restore, lm, head, bank, feature):
    names = [f"pivot-585/{k}-{job}.json" for k in ("trace", "chervil")]
    saved = preflight.read(p.ROOT / "pivot-chervil.json")
    check(all(sha(p.ROOT / k) == saved["hashes"][k] for k in names), "prior files")
    record, result = [preflight.read(p.ROOT / k) for k in names]
    old_folder = folder / "previous"
    out = []
    for i, row in enumerate(result["rows"]):
        tokens, states = prior.read_state(
            old_folder, record, job, i, head.weight.device
        )
        out.append(
            score_frame(
                h,
                bases,
                restore,
                states,
                tokens[:, 5 * (i % 2)].long(),
                lm,
                head,
                bank,
                feature,
                row,
            )
        )
    return out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"caraway-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-589"
        and not out.exists()
        and record["job"] == job
        and record["spec"] == p.spec()
        and len(record["rows"]) == 24,
        "originals",
    )
    bank, library = old.prior_codes(folder)
    lm, head, _ = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(sha(idx) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(v == record["weights"][k] for k, v in weights.items()), "weights")
    original = port.pack_model.tensor(
        source, index, f"{preflight.PREFIX}38.linear_attn.out_proj.weight"
    )
    saved = load_file(str(folder / f"blocks-{job}.safetensors"))
    check(
        set(saved) == {"4", "5", "6"}
        and all(
            w.dtype == original.dtype and w.equal(original[:, m.columns(int(k))])
            for k, w in saved.items()
        ),
        "saved attention blocks",
    )
    h = lm.layers[39].mlp.shared_expert
    digest = preflight.read(p.ROOT / f"pivot-569/sumac-{job}.json")["bundle"]
    check(library["prior"] == digest, "prior reference")
    bases, restore = a.recovered(h, folder / f"path-{job}.safetensors", digest)
    feature = reader.read(folder / "reader-0.safetensors", p.READER)
    w, _, q = bases[0]
    check(
        feature[0].double().equal(w[2:].cpu())
        and feature[1].equal((bank @ q.cpu()) @ w[2:].cpu().T),
        "locked reader",
    )
    controls = folder / "controls.json"
    check(
        sha(controls)
        == "fc04bcc6fdc0c553e6a8080661b750682aa4e117d0c22d89a5758f70f0fb1681",
        "prior controls",
    )
    rows = []
    bank = bank.to(head.weight.device)
    history = redo(folder, job, h, bases, restore, lm, head, bank, feature)
    print("recovered prior", job, len(history), flush=True)
    for i in range(24):
        tok, states = read_state(folder, record, job, i, head.weight.device)
        result = score_frame(
            h,
            bases,
            restore,
            states,
            tok[:, p.position(i)].long(),
            lm,
            head,
            bank,
            feature,
        )
        check(result["baseline"] == record["rows"][i]["baseline"], "held-out original")
        rows.append(result)
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "reader": p.READER,
        "calibration": sha(controls),
        "controls": preflight.read(controls),
        "precision": history,
        "trace": sha(trace),
        "library": library,
        "seal": sha(folder / "library.json"),
        "weights": weights,
        "prior": digest,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
