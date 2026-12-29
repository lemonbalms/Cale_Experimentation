"""Exercise the same Git checks at the root of a nested public lab."""

import subprocess

import pytest

from experiments.cale import git_run as g


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    g.git("init", "-q")
    root = tmp_path / "labs" / "circuit_library"
    panel = root / g.SOURCE / "match-206a"
    panel.mkdir(parents=True)
    (panel.parent / "example.py").write_text("print(1)\n")
    for name in g.INPUTS:
        (panel / name).write_text("{}\n")
    g.git("add", "labs")
    g.git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Freeze panel",
    )
    monkeypatch.chdir(root)
    return panel


def test_ignores_outputs_but_checks_every_input(lab):
    record = g.snapshot([lab.name])
    (lab / "trial-0.json").write_text("ignored")
    assert len(record["sha256"]) == 6
    g.verify(record)
    record["sha256"].pop("experiments/cale/example.py")
    with pytest.raises(ValueError, match="mismatch"):
        g.verify(record)


@pytest.mark.parametrize("staged", [True, False])
def test_rejects_changed_inputs(lab, staged):
    file = lab / "plain-2.json"
    file.write_text("[1]")
    if staged:
        g.git("add", str(file))
    with pytest.raises(subprocess.CalledProcessError):
        g.snapshot([lab.name])


def test_rejects_untracked_sources_and_invalid_panels(lab):
    with pytest.raises(ValueError):
        g.snapshot(["../other"])
    with pytest.raises(ValueError):
        g.snapshot(["match-999a"])
    (lab.parent / "extra.py").write_text("raise SystemExit")
    with pytest.raises(ValueError, match="untracked"):
        g.snapshot([lab.name])


def test_rejects_substituted_links(lab):
    file = lab / "predictions.json"
    file.unlink()
    file.symlink_to(lab / "rules.json")
    with pytest.raises(ValueError, match="symbolic"):
        g.snapshot([lab.name])
