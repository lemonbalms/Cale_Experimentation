"""Intervene in the head-7 output operator and run through both full suffixes."""

from functools import partial

import torch

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_alphabet_weights as weights
from experiments.cale import pivot_newline_verify as parent
from experiments.cale import pivot_strait_gpu as core
from experiments.cale.causal_stats import check


def corners(att, src, other, original):
    cols = core.base.columns([7]).to(original.device)
    heads = []
    for q, k, v in p.CORNERS:
        donor = {
            "q": other["q"],
            "k": core.splice(src["k"], other["k"], k, p.source),
            "v": core.splice(src["v"], other["v"], v, p.source),
        }
        after = core.attn.replay(att, src, donor, 12 + q)
        heads.append(core.base.exchange(original, after, cols))
    check(
        heads[0].equal(original)
        and core.attn.replay(att, src, other, 0).equal(original),
        "native heads",
    )
    return heads


def projections(w, ops, heads):
    check(w.equal(ops["restore"]), "restored operator")
    native = core.base.project(w, *heads)
    values = {}
    perturb = {}
    for edit in p.STATES:
        projected = core.base.project(ops[edit], *heads)
        if edit == "restore":
            check(projected.equal(native), "projected restore")
        values.update(
            {
                p.arm(edit, *s): x
                for s, x in zip(p.CORNERS, projected.unbind(), strict=True)
            }
        )
        distance = (projected[0].double() - native[0].double()).norm(dim=1)
        perturb[edit] = distance.cpu().tolist()
    check(
        tuple(values) == p.NAMES and core.base.project(w, *heads).equal(native),
        "operator rollback",
    )
    return values, perturb


def replay_pair(layer, pair, operators, head, job, *, cache, source, folder):
    att = layer.self_attn
    w = att.o_proj.weight
    if not cache:
        rows = weights.source_rows(source)
        check(rows.equal(head.weight[32:90].cpu()), "letter rows")
        ops, meta = weights.weights(
            w.cpu(), rows, folder / f"alphabet-{job}.safetensors"
        )
        cache["ops"] = {k: v.to(w.device) for k, v in ops.items()}
        cache["meta"] = meta
    a, b = [t["b"][0]["x"] for t in pair]
    check((a[:, 23] != b[:, 23]).all() and (a != b).sum() == 64, "cue")
    snaps = [core.attn.snapshot(layer, t, operators) for t in pair]
    for j, t in enumerate(pair):
        heads = corners(att, snaps[j], snaps[1 - j], t["input"]["heads"].cuda())
        values, delta = projections(w, cache["ops"], heads)
        core.shared.bridge.layer35(
            layer, t, values, prepare=partial(core.prepare, design=p)
        )
        t["out"].update(alphabet=cache["meta"], perturb=delta)


def run(dest, packed, source, folder, job):
    design = preflight.read(p.ROOT / "pivot-alphabet-inputs.json")
    check(
        design
        == {
            "source": p.spec()["plan"],
            "plan": lab_plan.digest(p.PLAN),
            "names": lab_plan.digest(p.NAMES),
        },
        "frozen design",
    )
    weights.check_letters(preflight.check_tokenizer(packed))
    prefix = f"prefix-{job}.json"
    check(
        (dest / prefix).read_bytes() == (p.ROOT / "pivot-664" / prefix).read_bytes(),
        "original prefix",
    )
    core.shared.run(
        dest,
        packed,
        source,
        folder,
        job,
        design=p,
        inputs=parent.INPUTS,
        tokens=parent.TOKENS,
        replay_pair=partial(replay_pair, cache={}, source=source, folder=folder),
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    params = vars(core.shared.port.cli.cli().parse_args())
    torch.set_num_threads(1)
    run(**params)
