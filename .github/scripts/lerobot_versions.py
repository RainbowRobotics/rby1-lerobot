"""The LeRobot versions the plugins support, read from one place.

The robot plugin's ``pyproject.toml`` is the single source of truth:

* ``[project] dependencies``: the ``lerobot>=X,<Y`` requirement users install against;
* ``[tool.rby1-lerobot] lerobot-tested``: the LeRobot releases CI gates on. Its
  lowest entry must equal the requirement's lower bound and its highest entry is
  the release the README and the GitHub Release name.

Commands (stdlib only, so they run before any dependency is installed):

  check                         fail when the pins, the tested list or the README disagree
  matrix --event E [--ref R]..  print the CI test matrix as JSON (``include`` entries)
  release TAG                   check a release tag; write release metadata to $GITHUB_OUTPUT
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROBOT_PKG = "lerobot-robot-rby1"
PACKAGES = (ROBOT_PKG, "lerobot-teleoperator-rby1")
READMES = ("README.md", f"{ROBOT_PKG}/README.md", "lerobot-teleoperator-rby1/README.md")
CI_EXTRAS = "core_scripts,training,remote"
UPSTREAM_MAIN = "git+https://github.com/huggingface/lerobot@main"
# The weekly run must not depend on which branch is the default: GitHub runs
# scheduled workflows on the default branch only, so it tests these refs itself.
SCHEDULED_REFS = ("main", "dev")
GATE_PYTHON = "3.12"
LATEST_EXTRA_PYTHON = "3.13"

_REQUIREMENT = re.compile(r"^lerobot\s*(?P<spec>[<>=!~].*)$")
_LOWER = re.compile(r">=\s*(?P<v>\d+(?:\.\d+)*)")
_UPPER = re.compile(r"<\s*(?P<v>\d+(?:\.\d+)*)")


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


@dataclass(frozen=True)
class Pins:
    """The LeRobot pins of one checkout."""

    requirement: str  # e.g. ">=0.7.1,<0.8"
    tested: tuple[str, ...]  # ascending
    versions: dict[str, str]  # package -> plugin version
    requirements: dict[str, str]  # package -> its own lerobot requirement

    @property
    def lower(self) -> str:
        match = _LOWER.search(self.requirement)
        if not match:
            raise SystemExit(f"{ROBOT_PKG}: no lower bound in lerobot{self.requirement}")
        return match["v"]

    @property
    def latest(self) -> str:
        return self.tested[-1]

    def spec(self, extras: str = CI_EXTRAS) -> str:
        return f"lerobot[{extras}]{self.requirement}"


def _read_pyproject(package: str, ref: str | None) -> dict:
    path = f"{package}/pyproject.toml"
    if ref is None:
        return tomllib.loads((ROOT / path).read_text())
    text = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:{path}"],
        check=True, capture_output=True, text=True,
    ).stdout
    return tomllib.loads(text)


def _lerobot_requirement(project: dict, package: str) -> str:
    for dep in project["dependencies"]:
        if match := _REQUIREMENT.match(dep.replace(" ", "")):
            return match["spec"]
    raise SystemExit(f"{package}: no lerobot requirement in pyproject.toml")


def read_pins(ref: str | None = None) -> Pins:
    """Pins of the working tree, or of a git ref (``origin/dev``)."""
    versions, requirements = {}, {}
    tested: list[str] | None = None
    for package in PACKAGES:
        data = _read_pyproject(package, ref)
        versions[package] = data["project"]["version"]
        requirements[package] = _lerobot_requirement(data["project"], package)
        if package == ROBOT_PKG:
            tested = data.get("tool", {}).get("rby1-lerobot", {}).get("lerobot-tested")
    pins = Pins(requirements[ROBOT_PKG], (), versions, requirements)
    # Refs older than the [tool.rby1-lerobot] table were tested on their lower bound only.
    tested = sorted(tested or [pins.lower], key=_version_key)
    return Pins(pins.requirement, tuple(tested), versions, requirements)


def consistency_errors(pins: Pins) -> list[str]:
    errors = []
    for package, requirement in pins.requirements.items():
        if requirement != pins.requirement:
            errors.append(f"{package}: lerobot{requirement} != {ROBOT_PKG}: lerobot{pins.requirement}")
    if pins.tested[0] != pins.lower:
        errors.append(f"lowest tested {pins.tested[0]} != lower bound {pins.lower} of lerobot{pins.requirement}")
    if upper := _UPPER.search(pins.requirement):
        errors += [
            f"tested {v} is outside lerobot{pins.requirement}"
            for v in pins.tested
            if _version_key(v) >= _version_key(upper["v"])
        ]
    if len(set(pins.versions.values())) != 1:
        errors.append(f"packages disagree on the plugin version: {pins.versions}")
    return errors


def readme_errors(pins: Pins) -> list[str]:
    """README statements that must follow the pins (install commands, requirement, table)."""
    errors = []
    for name in READMES:
        text = (ROOT / name).read_text()
        for line_no, line in enumerate(text.splitlines(), 1):
            where = f"{name}:{line_no}"
            for match in re.finditer(r"lerobot(?:\[[^\]]*\])?==(\d+(?:\.\d+)+)", line):
                if match[1] != pins.latest:
                    errors.append(f"{where}: installs lerobot {match[1]}, latest tested is {pins.latest}")
            for match in re.finditer(r"`lerobot([<>=!~]=?\d[^`]*)`", line):
                if match[1] != pins.requirement:
                    errors.append(f"{where}: states lerobot{match[1]}, the requirement is lerobot{pins.requirement}")
            for match in re.finditer(r"\*\*LeRobot (\d+(?:\.\d+)+)\*\*", line):
                if match[1] != pins.latest:
                    errors.append(f"{where}: names LeRobot {match[1]}, latest tested is {pins.latest}")
    errors += _compatibility_table_errors(pins, (ROOT / "README.md").read_text())
    return errors


def _compatibility_table_errors(pins: Pins, readme: str) -> list[str]:
    section = readme.split("## Compatibility", 1)
    if len(section) != 2:
        return ["README.md: no '## Compatibility' section"]
    rows = [line for line in section[1].splitlines() if line.startswith("|")][2:]  # skip header + rule
    if not rows:
        return ["README.md: the Compatibility table is empty"]
    plugin, lerobot = (cell.strip() for cell in rows[0].strip("|").split("|")[:2])
    version = pins.versions[ROBOT_PKG]
    errors = []
    if not plugin.startswith(version):
        errors.append(f"README.md Compatibility: first row is plugin {plugin!r}, package version is {version}")
    if lerobot != ", ".join(pins.tested):
        errors.append(f"README.md Compatibility: first row is LeRobot {lerobot!r}, tested is {', '.join(pins.tested)}")
    return errors


def matrix(event: str, refs: list[str]) -> list[dict]:
    """CI legs. Push / PR / release: the tested releases. Weekly / manual: also the
    newest release inside the requirement and upstream main, on every ref."""
    scheduled = event in ("schedule", "workflow_dispatch")
    legs = []
    for ref in refs or [""]:
        pins = read_pins(f"origin/{ref}" if ref else None)
        label = f"{ref} · " if ref else ""
        for version in pins.tested:
            pythons = [GATE_PYTHON] + ([LATEST_EXTRA_PYTHON] if version == pins.latest else [])
            legs += [
                {"ref": ref, "label": f"{label}lerobot {version}", "python": py,
                 "spec": f"lerobot[{CI_EXTRAS}]=={version}", "experimental": False}
                for py in pythons
            ]
        if scheduled:
            legs.append({"ref": ref, "label": f"{label}lerobot newest {pins.requirement}", "python": GATE_PYTHON,
                         "spec": pins.spec(), "experimental": False})
            legs.append({"ref": ref, "label": f"{label}lerobot main", "python": GATE_PYTHON,
                         "spec": f"lerobot[{CI_EXTRAS}] @ {UPSTREAM_MAIN}", "experimental": True})
    return legs


def _write_outputs(outputs: dict[str, str]) -> None:
    for key, value in outputs.items():
        print(f"{key}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as fh:
            fh.writelines(f"{key}={value}\n" for key, value in outputs.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    m = commands.add_parser("matrix")
    m.add_argument("--event", required=True)
    m.add_argument("--ref", action="append", default=[], help="branch to test (fetched as origin/<ref>)")
    r = commands.add_parser("release")
    r.add_argument("tag")
    args = parser.parse_args(argv)

    if args.command == "matrix":
        _write_outputs({"matrix": json.dumps({"include": matrix(args.event, args.ref)})})
        return 0

    pins = read_pins()
    errors = consistency_errors(pins) + readme_errors(pins)
    if args.command == "release":
        expected = args.tag.removeprefix("v")
        errors += [f"{p}: version {v} != tag {args.tag}" for p, v in pins.versions.items() if v != expected]
    if errors:
        print("\n".join(f"::error::{e}" for e in errors), file=sys.stderr)
        return 1
    if args.command == "release":
        _write_outputs({
            "lerobot_spec": f"lerobot{pins.requirement}",
            "lerobot_tested": ", ".join(pins.tested),
            "lerobot_latest": pins.latest,
        })
    else:
        print(f"ok: lerobot{pins.requirement}, tested {', '.join(pins.tested)}, plugins {pins.versions[ROBOT_PKG]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
