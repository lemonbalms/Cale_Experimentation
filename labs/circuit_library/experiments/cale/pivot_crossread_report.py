"""Transfer-only scoring on two independently frozen prompt formats."""

import json

from experiments.cale import pivot_fork_report as report


def main(root=report.p.ROOT):
    return report.main(root, "crossread")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
