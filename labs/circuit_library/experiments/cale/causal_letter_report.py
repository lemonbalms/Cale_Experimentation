"""Separate label, slot, and requested number under identical transfer criteria."""

from experiments.cale import causal_factor_report as base
from experiments.cale import causal_letter as p

FROZEN = "8fa20dc9d04fe4a2abc90b65fe7cb75a60505c2c2f6f670a2cc3abbafdb7c794"


def report(out):
    return base.report(out, p, FROZEN)


if __name__ == "__main__":
    base.main(p, FROZEN)
