"""No format-specific refitting of the scorer."""

from experiments.cale import pivot_crossread_report
from tests.test_cale_pivot_fork_report import verify


def test_frozen_crossread_recount():
    verify(pivot_crossread_report, "crossread")
