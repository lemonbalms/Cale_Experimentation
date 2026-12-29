"""Execute the numerical control for the layer 34 paired column comparison."""

from functools import partial

from experiments.cale import pivot_alignment as plan
from experiments.cale import pivot_conduit_gpu as g

upstream = plan.p.Study("conduit")


def reassign(h, row):
    z = g.pack(h).clone()
    plan.p.check(
        z[1:15].equal(z[1:2].expand_as(z[1:15])) and z[0].equal(z[15]), "history drift"
    )
    z[13:15] = z[0:1]
    plan.p.check([v[0] for v in row["reads"]] == [32, 33], "prior layers")
    row["discarded"] = []
    for _, values in row["reads"]:
        plan.p.check(
            values[13:15] == [values[1]] * 2 and values[0] == values[15], "dose drift"
        )
        row["discarded"].append(values[13:15])
        values[13:15] = [values[0]] * 2
    return z.flatten(0, 2)


def step(study, lm, head, layer, b, h, group, row, i, at, receive, basis, *, rec):
    if i == 34:
        h = reassign(h, row)
    return g.step(
        upstream if i < 34 else study,
        lm,
        head,
        layer,
        b,
        h,
        group,
        row,
        i,
        at,
        receive,
        basis,
        rec=rec,
    )


if __name__ == "__main__":
    args = vars(g.a.base.cli().parse_args())
    study = plan.Study()
    plan.p.check(args["dest"].name == "pivot-336", "alignment folder")
    rec = g.Recorder()
    g.a.run(
        **args, study=study, key="aligned", step=partial(step, rec=rec), recorder=rec
    )
