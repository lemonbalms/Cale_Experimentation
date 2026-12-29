"""Bind Cale's executable sources and native input files to a Git revision."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

SOURCE = Path("experiments/cale")
PANEL = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)+")
INPUTS = (
    "rules.json",
    "predictions.json",
    "plain-0.json",
    "plain-1.json",
    "plain-2.json",
)


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def snapshot(panels, revision=None):
    """Refuse a partial, dirty, or untracked run, including in a nested lab."""
    if (
        not panels
        or len(set(panels)) != len(panels)
        or not all(PANEL.fullmatch(name) for name in panels)
    ):
        raise ValueError("Expected distinct panel directory names")
    head = git("rev-parse", "HEAD").decode().strip()
    if revision is None:
        revision = head
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", revision):
        raise ValueError("Expected a full commit ID")
    git("merge-base", "--is-ancestor", revision, head)
    sources = set(SOURCE.glob("*.py"))
    tracked = {
        Path(p.decode())
        for p in git(
            "ls-tree", "-rz", "--name-only", revision, "--", str(SOURCE)
        ).split(b"\0")
        if p
    }
    if not sources or sources != {
        p for p in tracked if p.parent == SOURCE and p.suffix == ".py"
    }:
        raise ValueError("Missing or untracked Cale source")
    inputs = {SOURCE / panel / name for panel in panels for name in INPUTS}
    if not inputs <= tracked:
        raise ValueError("Uncommitted rules, predictions or native scores")
    paths = sorted(inputs | sources)
    if any(
        not p.is_file() or p.is_symlink() or p.resolve() != Path.cwd() / p
        for p in paths
    ):
        raise ValueError("Missing file or symbolic link")
    names = [str(p) for p in paths]
    git("diff", "--quiet", "--cached", revision, "--", *names)
    git("diff", "--quiet", revision, "--", *names)
    # Hash the actual working bytes, including any local line-ending changes.
    return {
        "revision": revision,
        "panels": sorted(panels),
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }


def verify(record):
    if record != snapshot(record["panels"], record["revision"]):
        raise ValueError("Run manifest mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    modes.add_parser("freeze").add_argument("panels", nargs="+")
    modes.add_parser("verify").add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "freeze":
            print(json.dumps(snapshot(args.panels), indent=2))
        else:
            record = json.loads(args.file.read_text())
            verify(record)
            print(f"Verified {len(record['sha256'])} files at {record['revision']}")
    except subprocess.CalledProcessError as exc:
        parser.error(
            f"Git check failed ({exc.cmd[1]}). Check the revision and local changes."
        )


if __name__ == "__main__":
    main()
