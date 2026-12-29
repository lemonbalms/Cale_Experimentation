"""Use identical bands and statistical criteria to the natural output transfer."""

import argparse
import json
from pathlib import Path

from experiments.cale import causal_cascade as p
from experiments.cale import causal_relay_report as relay

FROZEN = "df8a122a97a66384793a06c7f20118d2fd3dc1d17d3fc6a9296ad1f40afab61a"


def report(out):
    return relay.report(out, p, FROZEN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out", type=Path, nargs="?", default=Path(__file__).with_name(p.NAME)
    )
    print(json.dumps(report(parser.parse_args().out), indent=2))
