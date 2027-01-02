"""Generated-output directories must stay out of git.

train.py writes checkpoints/ and logs/; record_video.py writes its
RecordVideo episodes to videos/ by default (--output-dir default).
If any of those directories is missing from .gitignore, a plain
``git add .`` stages multi-megabyte binaries/logs for commit.

Stdlib only, runnable with pytest or unittest. The matcher below
implements the small subset of gitignore semantics these patterns
use (directory patterns and plain names); it is not a full
gitignore implementation.
"""

import fnmatch
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# One representative generated file per output directory.
GENERATED_FILES = {
    "checkpoints/checkpoint_100000.pth": "train.py checkpoint",
    "logs/training_20260101_000000.log": "train.py log",
    "videos/breakout-double-dqn-episode-0.mp4": "record_video.py episode",
}


def _patterns():
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _is_ignored(path, patterns):
    parts = path.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            directory = pattern[:-1]
            # A directory pattern matches that directory at any depth
            # (no leading slash in the patterns used here), and
            # everything under it.
            if "/" not in directory:
                if directory in parts[:-1]:
                    return True
            elif path == directory or path.startswith(directory + "/"):
                return True
        elif fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(parts[-1], pattern):
            return True
    return False


class TestGitignoreGeneratedOutputs(unittest.TestCase):
    def _assert_ignored(self, path):
        self.assertTrue(
            _is_ignored(path, _patterns()),
            f"{path} ({GENERATED_FILES[path]}) is not covered by "
            ".gitignore; git add . would stage it",
        )

    def test_checkpoints_are_ignored(self):
        self._assert_ignored("checkpoints/checkpoint_100000.pth")

    def test_logs_are_ignored(self):
        self._assert_ignored("logs/training_20260101_000000.log")

    def test_videos_are_ignored(self):
        self._assert_ignored("videos/breakout-double-dqn-episode-0.mp4")


if __name__ == "__main__":
    unittest.main()
