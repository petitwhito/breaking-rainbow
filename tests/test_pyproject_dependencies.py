"""Regression tests for the dependency declarations in pyproject.toml.

Gymnasium 1.0 removed the ``accept-rom-license`` extra (the ROMs are now
bundled with ale-py >= 0.9), so declaring ``gymnasium[accept-rom-license]``
silently does nothing on every Gymnasium version the lockfile resolves
(1.1.1 / 1.2.2): pip and uv only warn that the extra does not exist.
Likewise, an ``ale-py>=0.8.0`` floor still allows a release without the
bundled ROMs, where creating the Breakout environment fails unless AutoROM
was installed separately.
"""

import re
import unittest
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def declared_dependencies():
    text = PYPROJECT.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        try:
            import tomli as tomllib
        except ModuleNotFoundError:
            tomllib = None
    if tomllib is not None:
        return tomllib.loads(text)["project"]["dependencies"]
    # Fallback: pull the quoted strings out of the dependencies list.
    block = re.search(r"dependencies\s*=\s*\[(.*?)\]", text, re.DOTALL).group(1)
    return re.findall(r'"([^"]+)"', block)


def parse_requirement(requirement):
    match = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*(?:\[([^\]]*)\])?\s*(.*)$", requirement)
    name, extras, specifier = match.groups()
    extras = {extra.strip() for extra in (extras or "").split(",") if extra.strip()}
    return name.lower().replace("_", "-"), extras, specifier.strip()


def version_tuple(version):
    return tuple(int(part) for part in version.split("."))


class TestPyprojectDependencies(unittest.TestCase):
    def setUp(self):
        self.requirements = [parse_requirement(dep) for dep in declared_dependencies()]

    def test_no_removed_gymnasium_extra(self):
        # Removed in Gymnasium 1.0.0; see the Gymnasium release notes.
        for name, extras, _ in self.requirements:
            if name == "gymnasium":
                self.assertNotIn(
                    "accept-rom-license",
                    extras,
                    "gymnasium[accept-rom-license] no longer exists (Gymnasium >= 1.0)",
                )

    def test_ale_py_floor_bundles_roms(self):
        # ale-py >= 0.9 ships the Atari ROMs; below that, env creation needs
        # AutoROM, which nothing in this project installs anymore.
        floors = [
            specifier
            for name, _, specifier in self.requirements
            if name == "ale-py"
        ]
        self.assertTrue(floors, "ale-py must stay a declared dependency")
        for specifier in floors:
            match = re.search(r">=\s*([0-9][0-9.]*)", specifier)
            self.assertIsNotNone(match, f"ale-py needs a >= floor, got {specifier!r}")
            self.assertGreaterEqual(
                version_tuple(match.group(1)),
                (0, 9, 0),
                f"ale-py floor {match.group(1)} predates the bundled ROMs (0.9.0)",
            )


if __name__ == "__main__":
    unittest.main()
