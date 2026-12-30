"""Isolate the shared vector, its sigmoid and the four residual gain factors."""

from functools import partial

from experiments.cale import pivot_dispatch_gpu as base
from experiments.cale import pivot_injection as p
from experiments.cale.causal_stats import check

# All factorial arms except the two fixed paths allow adaptive routing.
HELD = {
    "gain": [1, 2, 4, 5, 6, 8, 11, 12],
    "shared": [1, 2, 3, 5, 6, 7],
    "gate": [1, 2, 3, 5, 6, 7, 11, 12],
}


def injection_dispatch(args):
    check(
        len(args) == 3 and args[1].shape == args[2].shape and args[1].shape[1] == 8,
        "eight routes",
    )
    return tuple(base.replace(x, [1, 5]) for x in args)


if __name__ == "__main__":
    args = vars(base.g.a.base.cli().parse_args())
    shift = {"pivot-" + t[0]: k for k, t in p.GROUPS.items()}[args["dest"].name]
    rec = base.carry.prior.Recorder()
    step = partial(
        base.step, rec=rec, exchange=injection_dispatch, held=HELD, repairs=((9, 14),)
    )
    base.g.a.run(**args, study=p.Study(shift), key="injection", step=step, recorder=rec)
