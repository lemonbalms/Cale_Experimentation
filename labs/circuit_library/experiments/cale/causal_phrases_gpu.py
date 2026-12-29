"""Exchange corresponding states of the same list, with no inference-time labels."""

import time
from functools import partial
from itertools import groupby

import torch

from experiments.cale import axis_runtime as rt
from experiments.cale import causal_headjoint_gpu as hook
from experiments.cale import causal_phrases as p
from experiments.cale import causal_writeparts_gpu as factor
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def batches(data, tok, lm, shard, module):
    ids, sites = p.prompts.encode(data, tok)
    check(
        lab_plan.digest(ids) == module.FINGERPRINTS[module.SEED][1]
        and lab_plan.digest(sites) == module.SITES,
        "wrong tokens",
    )
    entries = [
        (len(ids[i]), i)
        for i in range(0, len(ids), 2)
        if data[i]["block"] % 3 == int(shard)
    ]
    blocks = []
    for n, group in groupby(sorted(entries), lambda t: t[0]):
        indices = [k for _, i in group for k in (i, i + 1)]
        check(len(indices) % p.BATCH == 0, "batch balance")
        for pos in range(0, len(indices), p.BATCH):
            batch = indices[pos : pos + p.BATCH]
            x = torch.tensor([ids[j] for j in batch], device="cuda")
            check(x.shape == (p.BATCH, n), "no padding")
            h, kw = st.prepare(lm, x)
            names = [data[j]["id"] for j in batch]
            blocks.append(
                {
                    "x": x,
                    "initial": h,
                    "kw": kw,
                    "ids": names,
                    "last": torch.full(
                        (p.BATCH,), n - 1, dtype=torch.long, device=x.device
                    ),
                    "audit": {
                        "ids": names,
                        "offsets": [
                            [sites[j // 2][0], n, n - 56, n - 13] for j in batch
                        ],
                    },
                }
            )
    return blocks


def partner(x):
    return x[torch.arange(len(x), device=x.device) ^ 1]


def swap(z, h, f, g, site, log, _, *, design=p):
    check(
        len(z) % 2 == 0 and torch.equal(z[:, site], h + factor.multiply(f, g)),
        "assembly",
    )
    source = z[:, site]
    others = partner(source)
    values = {
        "all": others,
        "write": h + factor.multiply(partner(f), partner(g)),
        "f": h + factor.multiply(partner(f), g),
        "g": h + factor.multiply(f, partner(g)),
    }

    if "pre" in design.EDITS:
        values.pop("g")
        values["pre"] = partner(h) + factor.multiply(f, g)
        check(
            torch.equal(others, partner(h) + factor.multiply(partner(f), partner(g))),
            "complete donor",
        )

    def patch(x):
        a = z.clone()
        a[:, site] = x
        return a

    d = {
        "base": z,
        "noop": z.clone(),
        "replay": patch(partner(others)),
        "rebuild": patch(h + factor.multiply(f, g)),
    }
    rotations = rt.rotations(source)
    log["edits"] = {}
    for k, x in values.items():
        d[k] = patch(x)
        info = {"size": rt.length(source.double() - x.double()).tolist()}
        for r, (v, stats) in zip(
            p.ROT, rt.rotated_arms(source, x, rotations), strict=True
        ):
            d[k + "_" + r] = patch(v)
            info[r] = stats
        log["edits"][k] = info
    check(set(d) == set(design.ARMS), "arm coverage")
    return torch.cat([d[k] for k in design.ARMS])


@torch.inference_mode()
def execute(args, module):
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    data = module.rows()
    rules = module.contract_for(data, module.RULES)
    check(not path.exists() and preflight.read(out / "rules.json") == rules, "protocol")
    lm, head, tok = st.load_trunk(packed)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    rows = [r for r in data if r["block"] % 3 == int(shard)]
    blocks = batches(data, tok, lm, shard, module)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in module.ARMS}
    start = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        if i < 19:
            st.iterate(lm, head, layer, i, blocks, state, "base", None, {})
        else:
            if i == 19:
                runs = [
                    {"kw": b["kw"], "h": h, "x": b["x"]}
                    for b, h in zip(blocks, state.pop("base"), strict=True)
                ]
            for j, (b, run) in enumerate(zip(blocks, runs, strict=True)):
                z = (
                    hook.gated(
                        layer, b, run, None, factorize=partial(swap, design=module)
                    )
                    if i == 19
                    else st.forward(layer, run, run["h"])
                )
                parts = dict(zip(module.ARMS, z.chunk(len(module.ARMS)), strict=True))
                check(
                    all(
                        torch.equal(parts["base"], parts[k])
                        for k in ("noop", "replay", "rebuild")
                    ),
                    "non-exact replay",
                )
                if i == 19:
                    runs[j] = rt.expand(b, z.cpu(), lm, len(module.ARMS))
                elif i < 39:
                    run["h"] = z.cpu()
                else:
                    for k, v in parts.items():
                        scores[k].update(st.decode(lm, head, v, b))
                    run["h"] = None
                del parts, z
        st.release(layer)
        if (i + 1) % 5 == 0:
            st.progress(i, start)
    st.check_result(scores, rows)
    full.dump(
        path,
        {
            "rules": lab_plan.digest(rules),
            "rows": lab_plan.digest(rows),
            "scores": scores,
            "diagnostics": [b["audit"] for b in blocks],
        },
    )
    print("verified", shard, len(rows), flush=True)


def run(module=p):
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        execute(rt.base.line.gpu.link.parser(), module)


if __name__ == "__main__":
    run()
