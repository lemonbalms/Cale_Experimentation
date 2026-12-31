"""Toggle the membership and rank of a single expert without changing rank weights."""

import torch

from experiments.cale import pivot_routeatom as p
from experiments.cale import pivot_routesplit_gpu as g
from experiments.cale.causal_stats import check


def crossed(source, target, reverse=False):
    """Pair disjoint ids by rank. Keep the eight experts distinct in both hybrids."""
    check(
        source.shape == target.shape and source.ndim == 2 and source.shape[1] == 8,
        "rank layout",
    )
    members, orders = [], []
    for x, y in zip(source.tolist(), target.tolist(), strict=True):
        check(len(set(x)) == len(set(y)) == 8, "duplicate id")
        gone = [i for i in x if i not in y]
        added = [i for i in y if i not in x]
        if reverse:
            added.reverse()
        fwd = dict(zip(gone, added, strict=True))
        back = dict(zip(added, gone, strict=True))
        m = [fwd.get(i, i) for i in x]
        o = [back.get(i, i) for i in y]
        check(
            set(m) == set(y) and set(o) == set(x) and [fwd.get(i, i) for i in o] == y,
            "factorial",
        )
        members.append(m)
        orders.append(o)
    return source.new_tensor(members), target.new_tensor(orders)


def toggle(x, m, j):
    """Insert only the j-th substitution or undo only that substitution."""
    one, omit = x.clone(), m.clone()
    one[:, j] = m[:, j]
    omit[:, j] = x[:, j]
    return one, omit


def extend(ex, bank, mixed, stages):
    formula = p.RULES["heads"]
    base = {k: bank[k] for k in formula}
    weights = mixed["w"]
    target = mixed["ids"]

    def compute(k, ids):
        return g.tally.fixed(
            ex, base[k]["x"].contiguous(), ids.contiguous(), weights.contiguous()
        )

    def total(key):
        return g.combine(base, formula, key)

    shared, res, gain = map(total, ("shared", "res", "gain"))

    def join(rows):
        z = sum(rows[k].double() * c for k, c in formula.items()).to(shared.dtype)
        return res + g.product(z + shared, gain)

    raw, switched = {}, {}
    values = {k: {} for k in ("member", "order", "altMember", "altOrder")}
    changes = {}
    for k, row in base.items():
        x = row["ids"]
        m, o = crossed(x, target)
        alt, alt_order = crossed(x, target, True)
        changes[k] = m
        raw[k] = compute(k, x)
        switched[k] = compute(k, target)
        for name, ids in zip(values, (m, o, alt, alt_order), strict=True):
            values[name][k] = compute(k, ids)
    check(
        join(raw).equal(stages["weights"]) and join(switched).equal(stages["fixed"]),
        "frozen weights",
    )
    out = {name: join(rows) for name, rows in values.items()}
    for k, row in base.items():
        x, m = row["ids"], changes[k]
        restored = m.clone()
        for j in range(8):
            one, omit = toggle(x, m, j)
            restored[:, j] = x[:, j]
            # Keep the original full batch when only a few rows change.
            if torch.equal(x[:, j], m[:, j]):
                a, b = stages["weights"], out["member"]
            else:
                a = join({**raw, k: compute(k, one)})
                b = join({**values["member"], k: compute(k, omit)})
            out[f"one.{k}.{j}"] = a
            out[f"omit.{k}.{j}"] = b
        check(
            restored.equal(x) and compute(k, restored).equal(raw[k]),
            "reverse substitutions",
        )
    out["restored"] = join({k: compute(k, row["ids"]) for k, row in base.items()})
    check(
        out["restored"].equal(stages["weights"])
        and set(out) == set(p.FACTORS + p.LOCAL),
        "restore comparison",
    )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    g.run(
        **vars(g.g.port.cli.cli().parse_args()),
        p=p,
        number=816,
        tag="routeatom",
        extend=extend,
    )
