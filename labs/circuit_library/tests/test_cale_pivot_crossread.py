"""No resampling or refitting for task transfer."""

from experiments.cale import pivot_fork as p


def test_languages_use_new_letter_sets_and_the_same_temporal_probes():
    ko = p.Study()
    x = p.Study("crossread")
    assert x.steps == ko.steps and x.ARMS == ko.ARMS and x.REPLAYS == ko.REPLAYS
    assert x.PLAN["templates"] == (p.task.TASKS[2], p.task.TASKS[0])
    assert x.PLAN["parent"] == p.lab_plan.digest(ko.PLAN)
    a = {frozenset(w) for row in x.panels() for w in row}
    assert len(a) == 192 and a.isdisjoint(
        {frozenset(w) for row in p.PAST + ko.panels() for w in row}
    )
    assert len(x.metadata(1)["words"]) == 128 and x.inputs() != ko.inputs()
