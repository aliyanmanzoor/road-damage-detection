"""Session-level guard ensuring tests never modify tracked files in results/."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _snapshot_tracked_results() -> dict[str, bytes]:
    res = subprocess.run(
        ["git", "ls-files", "results/"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return {}
    snap: dict[str, bytes] = {}
    for rel in res.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        p = REPO_ROOT / rel
        if p.is_file():
            snap[rel] = hashlib.sha256(p.read_bytes()).digest()
    return snap


@pytest.fixture(scope="session", autouse=True)
def guard_tracked_results_directory():
    before = _snapshot_tracked_results()
    yield
    after = _snapshot_tracked_results()
    changed = [
        k for k in set(before) | set(after)
        if before.get(k) != after.get(k)
    ]
    assert not changed, f"Tests modified tracked files under results/: {changed}"
