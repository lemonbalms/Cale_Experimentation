"""Stream the same paired rows through fixed post-layer interventions."""

import time

import torch

from experiments.cale import axis_runtime as rt
from experiments.cale import causal_phrases_gpu as core
from experiments.cale import full, lab_plan, preflight, relay_runtime
from experiments.cale import lab_stream as st
from experiments.cale.causal_stats import check


def rotated(d, log, key, origin, site):
    """Create both controls from the actual start, including for reverse edits."""
    x, y = d[origin][:, site], d[key][:, site]
    magnitude = (x.double() - y.double()).norm(dim=-1)
    info = {"size": rt.length(x.double() - y.double()).tolist()}
    for r, (v, stats) in zip(
        core.p.ROT, rt.rotated_arms(x, y, rt.rotations(x)), strict=True
    ):
        check(
            torch.allclose(
                magnitude, (x.double() - v.double()).norm(dim=-1), rtol=1e-9, atol=0
            ),
            "token magnitude",
        )
        q = d[origin].clone()
        q[:, site] = v
        d[key + "_" + r] = q
        info[r] = stats
    log.setdefault("edits", {})[key] = info


def replace(x, y, site):
    result = x.clone()
    result[:, site] = y[:, site]
    return result


def exchange(z, site):
    return replace(z, core.partner(z), site)


def verify(d, identities):
    for a, b in identities:
        check(torch.equal(d[a], d[b]), f"state restoration {a}/{b}")


@torch.inference_mode()
def execute(args, m, program, *, final_forward=None):
    out, packed, source, shard = (args[k] for k in ("out", "packed", "source", "shard"))
    path = out / f"part-{shard}.json"
    data = m.rows()
    rules = m.contract_for(data, m.RULES)
    check(not path.exists() and preflight.read(out / "rules.json") == rules, "protocol")
    lm, head, tok = st.load_trunk(packed)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    rows = [r for r in data if r["block"] % 3 == int(shard)]
    blocks = core.batches(data, tok, lm, shard, m)
    state = st.batch_state(blocks, ["base"])
    scores = {k: {} for k in m.ARMS}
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
                if i == 39 and final_forward is not None:
                    z = final_forward(layer, run, run["h"], b["audit"])
                else:
                    z = st.forward(layer, run, run["h"])
                if i == 19:
                    check(
                        z.dtype == torch.bfloat16
                        and all(
                            n == z.size(1) and (lo, hi) == (n - 56, n - 13)
                            for _, n, lo, hi in b["audit"]["offsets"]
                        ),
                        "sites",
                    )
                arms, d, identities = program(i, z, b["audit"])
                verify(d, identities)
                check(
                    set(d) == set(arms)
                    and all(v.shape[0] == m.BATCH for v in d.values()),
                    "arms",
                )
                if i == 39:
                    check(arms == m.ARMS, "output arm order")
                    for k in arms:
                        scores[k].update(st.decode(lm, head, d[k], b))
                    run["h"] = None
                elif len(z) != m.BATCH * len(arms):
                    h = torch.cat([d[k] for k in arms]).cpu()
                    runs[j] = rt.expand(b, h, lm, len(arms))
                else:
                    # At a fixed width the program must return the original chunks.
                    check(
                        all(
                            d[k].data_ptr() == chunk.data_ptr()
                            for k, chunk in zip(arms, z.chunk(len(arms)), strict=True)
                        ),
                        "unpacked edit",
                    )
                    run["h"] = z.cpu()
                del d, z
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


def run(module, program, *, final_forward=None):
    torch.set_num_threads(2)
    with relay_runtime.bounded():
        execute(
            rt.base.line.gpu.link.parser(), module, program, final_forward=final_forward
        )
