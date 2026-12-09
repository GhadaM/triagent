"""Helpers shared by the training scripts."""

import subprocess


def git_state() -> dict[str, str]:
    """The current commit, and whether there are uncommitted changes."""

    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return result.stdout.strip()

    return {
        "git_commit": git("rev-parse", "--short", "HEAD") or "unknown",
        "git_dirty": str(bool(git("status", "--porcelain"))).lower(),
    }
