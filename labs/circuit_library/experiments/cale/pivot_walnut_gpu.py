"""Add or remove one factor from a fixed origin, then restore the real vocabulary."""

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_beacon_gpu as beacon
from experiments.cale import pivot_pecan_gpu as old
from experiments.cale import pivot_walnut as p
from experiments.cale.causal_stats import check

prior, mix = old.prior, old.mix


def axis3(vector):
    return beacon.unit(vector.reshape(4, -1)[3])


def exchanges(x, vector):
    prev = old.exchanges(x, vector)
    states = {
        "H": x,
        "P": prev["core"],
        "T": prev["three"],
        "PT": prev["plus3"],
        "R": prior.path.swap(prev["rest"], 8),
        "PR": prior.path.swap(x, 5),
        "TR": prev["rest"],
        "PTR": prev["full"],
    }
    u = axis3(vector)
    a = x.chunk(4, 1)[3].double()
    b = states["T"].chunk(4, 1)[3].double()
    s = ((b - a) @ u)[:, None] * u
    # Select exact endpoints instead of adding independently rounded factors.
    for label in ("P", "PR"):
        for suffix, part in (("S", a + s), ("U", b - s)):
            states[label + suffix] = torch.cat(
                (*states[label].chunk(4, 1)[:3], part.to(x.dtype)), 1
            )
        check(
            prior.path.swap(states[label + "S"], 8).equal(states[label + "U"]),
            "stream 3 complement",
        )
    for key in ("H", "P", "T", "PT"):
        i = p.LABELS.index(key)
        check(
            prior.path.swap(states[key], 13).equal(states[p.LABELS[7 - i]]),
            "cube symmetry",
        )
    check(tuple(states) == p.LABELS, "states")
    return states


def mixed_controls(x, y):
    # Pair adjacent magnitudes at the start, holding that order for both turns.
    turns = prior.lattice.rotate(x, y, ordered=True)
    z = torch.stack(
        [v.double() - x.double() for v in (y, turns["plus"], turns["minus"])], 1
    )
    return turns, (z @ z.transpose(-1, -2)).tolist()


def reader(head, pair, vector, file, first, states, scores, raw, pack):
    idx = torch.tensor([ord(k) - 33 for k in pair], device=head.weight.device)
    rows = head.weight.index_select(0, idx)
    if first:
        check(not file.exists(), "fresh row snapshot")
        save_file({"rows": rows.cpu()}, str(file))
    restored = load_file(str(file))["rows"].to(rows.device)
    check(restored.equal(rows), "saved reader")
    edits, detail = beacon.variants(rows, axis3(vector))
    originals = {k: raw(states[k]) for k in p.READER}
    try:
        for which, suffix in zip(p.VARIANTS, ("", "_plus", "_minus"), strict=True):
            change = edits["erase" + suffix]
            head.weight.index_copy_(0, idx, change)
            check(head.weight.index_select(0, idx).equal(change), "row installation")
            for key, before in originals.items():
                y = raw(states[key])
                scores["reader." + which + "." + key] = pack(y)
                y.index_copy_(1, idx, before.index_select(1, idx))
                check(y.equal(before), "untouched logits")
    finally:
        head.weight.index_copy_(0, idx, restored)
    check(
        rows.equal(head.weight.index_select(0, idx))
        and all(raw(states[k]).equal(before) for k, before in originals.items()),
        "full logits after disk restoration",
    )
    return {
        "gram": detail["gram"]["erase"],
        "before": detail["projection"],
        "after": detail["after"]["erase"],
    }


class Experiment(old.Experiment):
    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        host, donor = refs
        t = self.slot
        if i == 0:
            self.mix = mix.parameters(mixer)[0]
            self.vectors = prior.g.iris.r.data()
        pair = p.PANELS[i // 8][:2]
        vector = torch.tensor(
            self.vectors[pair], device=initial.device, dtype=torch.float64
        )
        x = t["tails"][p.NATIVE].to(initial.device)
        targets = exchanges(x, vector)

        def apply(tail):
            h = t["states"]["clean"].clone()
            h[:, -1] = tail
            out, r = prior.pine.trial.capture(layer, t["b"][0], h, host)
            check(
                r["attention"].equal(host["attention"])
                and out[:, -1].equal(r["z"] + r["write"]),
                "attention and endpoint",
            )
            return out, r

        clean, base = apply(x)
        check(all(base[k].equal(host[k]) for k in ("z", "write")), "host replay")

        def actual(x):
            return mixer(x[:, None])[:, 0]

        scores = {"host": pack(initial)}
        streams, grams, bank = {}, {}, {"host": actual(host["z"] + host["write"])}

        def record(tail, label, cross=False):
            out, r = apply(tail)
            check(out[:, :-1].equal(clean[:, :-1]), "locked prefix")
            if label == "PTR":
                check(all(r[k].equal(donor[k]) for k in ("z", "write")), "full swap")
            states = old.grid(host, r, self.mix, actual, cross)
            for k in p.CORNERS:
                scores[label + "." + k] = pack(raw(states[k]))
            if cross:
                bank[label] = states["skip"]
                m = {n: states[f"m{n}"] if n != 7 else states["skip"] for n in p.MIX}
                for n, z in m.items():
                    scores[f"{label}.m{n}"] = pack(raw(z))
                for a, b in p.MIX_EDGES:
                    edge = f"{label}.m{a}{b}"
                    turns, grams[edge] = mixed_controls(m[a], m[b])
                    for v, y in turns.items():
                        scores[edge + "." + v] = pack(raw(y))

        for name, tail in targets.items():
            if name == "H":
                for k in p.CORNERS:
                    scores[name + "." + k] = scores["host"]
            else:
                record(tail, name, name in p.MIXED)
        for edge, (a, b, part) in p.EDGES.items():
            turns, streams[edge] = old.controls(targets[a], targets[b])
            for v in p.NULLS:
                record(turns[v], edge + "." + v)
        snapshot = self.dest.parent / f"walnut-{pair}-{self.job}.safetensors"
        check(tuple(bank) == p.READER, "reader states")
        info = reader(
            self.head, pair, vector, snapshot, i % 16 == 0, bank, scores, raw, pack
        )
        check(logits(host["z"] + host["write"]).equal(initial), "restored host")
        if i == 31:
            check(
                all(
                    a.equal(b)
                    for a, b in zip(self.mix, mix.parameters(mixer)[0], strict=True)
                ),
                "unchanged mixer",
            )
        return {
            "routes": {
                "cube": {
                    "scores": scores,
                    "streams": streams,
                    "mixed": grams,
                    "reader": info,
                    "controls": {},
                }
            }
        }


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    prior.run(
        **vars(prior.g.iris.g.cli.cli().parse_args()),
        trial=Experiment,
        plan=p,
        key="walnut",
    )
