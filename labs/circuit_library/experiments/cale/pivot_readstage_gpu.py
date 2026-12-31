"""Recombine strict subsets at multiple live boundaries of the final two layers."""

import json

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_readbasis_gpu as old
from experiments.cale import pivot_readstage as p
from experiments.cale.causal_stats import check

g, ref = old.g, old.ref


def vectors(u, v, mean):
    base = u[:, 2:4].double()
    change = v[:, 2:4].double() - base
    mu = mean[2:4].double()
    residue = change - mu
    _, _, rot, geometry = old.components(change, mu)
    sent = {}
    for k in range(16):
        a = (v if k & 8 else u).clone()
        mixed = base.clone() if k & 1 else torch.zeros_like(base)
        if k & 2:
            mixed += mu
        if k & 4:
            mixed += residue
        a[:, 2:4] = mixed.to(a.dtype)
        sent[str(k)] = a
    for key in ("h2", "h3"):
        sent[key] = old.prev.splice(u, v, key)
    sent["rot"] = old.update(u, rot)
    sent["rotRest"] = old.update(sent["9"], rot)
    sent["undo"] = sent["15"].clone()
    sent["undo"].copy_(u)
    check(
        sent["1"].equal(u)
        and sent["15"].equal(v)
        and sent["7"].equal(old.prev.splice(u, v, "p2"))
        and sent["9"].equal(old.prev.splice(v, u, "p2")),
        "component closure",
    )
    return sent, geometry


def predict(bank, rule):
    terms = p.RULES[rule]
    check("15" not in terms and sum(terms.values()) == 1, "proper subsets")
    return sum(bank[k].double() * w for k, w in terms.items()).to(bank["1"].dtype)


def record(site, bank, log):
    basis = bank["1"]
    truth = bank["15"]

    def dist(z):
        return (z.double() - truth.double()).flatten(1).square().sum(1)

    log[site] = torch.stack(
        [dist(basis), *(dist(predict(bank, r)) for r in p.RULES)], 1
    ).tolist()


def tip(x):
    return x.reshape(64, 64, -1)[:, -1].clone()


def patch(x, y):
    z = x.reshape(64, 64, -1).clone()
    check(z[:, -1].shape == y.shape and z.dtype == y.dtype, "scope")
    z[:, -1] = y
    return z.reshape_as(x)


def enter(layer, reads, swap):
    def hook(_, args):
        check(len(args) == 1 and "att" not in reads, "one hyper connection")
        reads["att"] = tip(args[0])
        if "att" in swap:
            return (patch(args[0], swap["att"]),)

    return layer.mlp_hyper_connection.register_forward_pre_hook(hook)


def cross(layer, args, x, y, h, mean, info, path, log):
    lo, _ = ref.projected(layer, args, x)
    check(lo.equal(y), "clean")
    a = x.clone()
    a[:, -1] = h[:, -1]
    low, u = ref.projected(layer, args, a)
    high, v = ref.projected(layer, args, h)
    if not mean:
        mean.extend(old.archive(v.double() - u.double(), path))
    sent, geometry = vectors(u, v, mean[0])
    info.append(geometry.tolist())
    table = {"high": high[:, 60:].contiguous().cpu()}
    streams = {"proj": {}, "att38": {}, "exit38": {}}

    def replay(mask, swap):
        seen = {}

        def output(_, args, z):
            check("proj" not in seen, "one projection")
            seen["proj"] = tip(z)
            if "proj" in swap:
                return patch(z, swap["proj"])

        with (
            layer.linear_attn.out_proj.register_forward_hook(output),
            enter(layer, seen, swap),
        ):
            r, _ = ref.projected(layer, args, a, expected=u, send=mask)
        check(
            r[:, :-1].equal(low[:, :-1]) and set(seen) == {"proj", "att"}, "last only"
        )
        return r[:, -1].clone(), seen

    for k in p.BASIC:
        last, q = replay(sent[k], {})
        streams["proj"][k] = q["proj"]
        streams["att38"][k] = q["att"]
        streams["exit38"][k] = last
        table[k] = last.cpu()
        if k in ("1", "15", "undo"):
            check(last.equal((high if k == "15" else low)[:, -1]), "endpoint")
    for site, bank in streams.items():
        record(site, bank, log)
        if site == "exit38":
            for rule in p.RULES:
                table[site + "." + rule] = predict(bank, rule).cpu()
        else:
            name = "att" if site == "att38" else "proj"
            for rule in p.RULES:
                last, _ = replay(u, {name: predict(bank, rule)})
                table[site + "." + rule] = last.cpu()
            last, _ = replay(u, {name: bank["15"]})
            check(last.equal(high[:, -1]), "restore high at internal boundary")
    return table


def finish(layer, args, x, y, table, log):
    high = x.clone()
    high[:, 60:] = table.pop("high").cuda()
    clean = g.st.forward(layer, args, x)
    check(clean.equal(y), "clean replay")
    paths = {"clean": clean[:, -1].clone()}
    att = {}
    for k, state in table.items():
        z = high.clone()
        z[:, -1] = state.cuda()
        if k == "15":
            check(z.equal(high), "exact high input")
        seen = {}
        with enter(layer, seen, {}):
            out = g.st.forward(layer, args, z)
        att[k] = seen["att"]
        paths[k] = out[:, -1].clone()
    check(paths["1"].equal(paths["undo"]), "restore")
    record("att39", att, log)
    record("exit39", paths, log)
    z = high.clone()
    z[:, -1] = table["1"].cuda()
    for rule in (*p.RULES, None):
        value = predict(att, rule) if rule else att["15"]
        seen = {}
        with enter(layer, seen, {"att": value}):
            out = g.st.forward(layer, args, z)
        check(seen["att"].equal(att["1"]), "identical base attention")
        if rule:
            paths["att39." + rule] = out[:, -1].clone()
            paths["exit39." + rule] = predict(paths, rule)
        else:
            check(out[:, -1].equal(paths["15"]), "restore high at 39")
    return paths


def readout(head, states, ids):
    """Supplemental diagnostic only. Keep the real vocabulary call unchanged."""
    gold = ids[:, 0]
    choice = torch.stack((gold, torch.full_like(gold, 32)), 1)
    rows = head.weight[choice].double()
    offsets = None if head.bias is None else head.bias[choice].double()
    pairs = []
    for k in p.ARMS:
        x = states[k].reshape(len(ids), 1, -1)
        y = (x.double() * rows).sum(-1)
        if offsets is not None:
            y += offsets
        pairs.append(y)
    return torch.stack(pairs)


def emit(lm, head, t, job):
    fixed = torch.tensor([ord(c) - 33 for c in p.LETTERS], device="cuda")
    ids = torch.tensor(p.labels(job, t["n"]), device="cuda")
    paths = t.pop("paths")
    paths["native"] = t["states"]["clean"][:, -1].contiguous().cuda()
    z = {k: lm.hyper_connection_mixer(a[:, None]) for k, a in paths.items()}
    log = t.pop("distances")
    record("mixer", z, log)
    check(tuple(log) == p.SITES, "all sites")
    for rule in p.RULES:
        z["mixer." + rule] = predict(z, rule)
    check(set(z) == set(p.ARMS), "score coverage")
    scores = []
    for k in p.ARMS:
        y = head(z[k]).squeeze(1)
        if k == "native":
            check(y.equal(g.capture.old.raw(lm, head, paths[k])), "native logits")
            digest = g.g.pre.digest(y)
        scores.append(torch.cat([g.capture.scores(y, ids), y[:, fixed].float()], 1))
    t["out"] = {
        "ids": ids.tolist(),
        "nativeHash": digest,
        "scores": torch.stack(scores).tolist(),
        "distances": log,
        "readout": readout(head, z, ids).tolist(),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-801"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-readstage-inputs.json"),
        "manifest",
    )
    tokens = preflight.read(p.ROOT / "pivot-readstage-tokens.json")[job]
    file = p.ROOT / "pivot-745" / p.bundle.NAME
    tool = p.bundle.Intervention(file)
    mean, info = [], []
    evidence = folder / f"basis-{job}.fp32"
    anchor = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    counts = []
    n = 0

    def inputs(tok):
        seq = p.encode(tok, job)
        check(lab_plan.digest(seq) == tokens, "tokens")
        return seq

    def step(layer, lm, head, i, t):
        nonlocal n
        j = n % p.N
        check(n // p.N == i and (layer.ple is not None) == (i == 1), "layer order")
        n += 1
        if not j:
            layer.mlp.experts = g.grid.Fold(layer.mlp.experts.ex)
        t["n"] = j
        x = t["states"]["clean"].cuda()
        args, rb = t["b"]
        y = g.st.forward(layer, args, x)
        r = g.st.forward(layer, rb, t["roll"])
        check(y.roll(17, 0).equal(r), "permutation")
        t["states"]["clean"] = y.cpu()
        t["roll"] = r.cpu()
        del r
        if 34 <= i <= 38:
            if i == 34:
                h = tool.apply(x, layer=34, direction="toCapital")
                h[:, 59] = x[:, 59]
            else:
                h = x.clone()
                h[:, 60:] = t.pop("high").cuda()
            if i < 38:
                u = g.st.forward(layer, args, h)
                check(u[:, :60].equal(y[:, :60]), "unchanged prefix")
                t["high"] = u[:, 60:].contiguous().cpu()
            else:
                t["table"] = cross(
                    layer,
                    args,
                    x,
                    y,
                    h,
                    mean,
                    info,
                    evidence,
                    t.setdefault("distances", {}),
                )
        elif i == 39:
            t["paths"] = finish(layer, args, x, y, t.pop("table"), t["distances"])
        check(g.st.forward(layer, args, x).equal(y), "restored")
        if i == 39:
            emit(lm, head, t, job)
        if j == p.N - 1:
            ex = layer.mlp.experts
            check(
                ex.calls == p.CALLS[i] and ex.audits == ex.calls - 1 and ex.full == 1,
                "experts",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            print("completed", i, flush=True)

    report = g.port.compute(packed, source, job, step, prompts=inputs)
    check(
        n == 40 * p.N
        and report["tokens"] == tokens
        and all(report[k] == anchor[k] for k in ("source", "weights", "prior")),
        "checkpoint",
    )
    check(
        len(mean) == 2
        and len(info) == p.N
        and report["weights"]["source38"]
        == "4ba3386f55e836b3ffb1dcaeb21193b02972d995ef3e4f8ac189d495679592f0",
        "weight binding",
    )
    report.update(
        archive=mean[1],
        geometry=info,
        spec=p.spec(),
        undo_layers=40,
        fold=counts,
        artifact=p.bundle.SHA,
    )
    full.atomic(path, json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
