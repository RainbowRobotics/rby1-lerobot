"""tools/rby1_env.py: what `make install` asks for, and what it says about an environment."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("rby1_env", ROOT / "tools" / "rby1_env.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_requirements() -> None:
    args = tool.requirements(["spacemouse"], "aarch64", (3, 12))
    assert re.fullmatch(r"lerobot\[core_scripts,remote\]==0\.7\.\d+", args[0])
    assert [a for a in args if a.endswith("aarch64.whl")]  # the robot computers' pyrealsense2
    assert [args[i + 1] for i, a in enumerate(args) if a == "-e"] == [str(ROOT / p) for p in tool.PACKAGES]
    assert re.fullmatch(r"lerobot_teleoperator_spacemouse4rby1 @ git\+https://\S+@[0-9a-f]{40}#subdirectory=\S+", args[-1])
    assert not [a for a in tool.requirements([], "x86_64", (3, 12)) if a.endswith(".whl") or "git+" in a]
    assert "torch>=2.10" in args


def test_doctor_names_a_command_that_does_not_start(tmp_path, monkeypatch, capfd) -> None:
    # Like lerobot 0.7.1 with torch 2.7: the import fails once, and passes when tried again in the same process.
    scripts = tmp_path / "lerobot" / "scripts"
    scripts.mkdir(parents=True)
    (tmp_path / "lerobot" / "policy.py").write_text("raise RuntimeError('Unexpected optimization option x')\n")
    for command in tool.COMMANDS:
        broken = command in ("lerobot-record", "lerobot-rollout")
        (scripts / f"{command.replace('-', '_')}.py").write_text("import lerobot.policy\n" if broken else "")
    for package in (tmp_path / "lerobot", scripts):
        (package / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    report = tool.Report()
    tool.check_commands(report)
    assert report.failed
    assert capfd.readouterr().out.splitlines() == [
        "  FAIL  lerobot-record does not start: RuntimeError: Unexpected optimization option x",
        "  FAIL  lerobot-rollout does not start: RuntimeError: Unexpected optimization option x",
        "  ok    lerobot-teleoperate, lerobot-replay can be started",
    ]


def test_every_command_of_the_check_exists() -> None:
    scripts = {e.name for e in importlib.metadata.entry_points(group="console_scripts")}
    assert set(tool.COMMANDS) <= scripts


def test_every_package_of_the_repository_is_installed() -> None:
    assert sorted(p.parent.name for p in ROOT.glob("lerobot-*/pyproject.toml")) == sorted(tool.PACKAGES)


def test_unknown_component() -> None:
    with pytest.raises(SystemExit, match="Unknown component 'nope'; components.toml has: spacemouse"):
        tool.requirements(["nope"], "x86_64", (3, 12))


class _Dist:
    version = "0.2.0"

    def __init__(self, name, url=None):
        self.metadata, self._url = {"Name": name}, url

    def read_text(self, name):
        return self._url and json.dumps(self._url)


def test_saved_packages_can_be_installed_again(tmp_path, monkeypatch) -> None:
    dists = [
        _Dist("numpy"),
        _Dist("old_plugin", {"url": "file:///home/x/old%20plugin", "dir_info": {"editable": True}}),
        _Dist("mouse", {"url": "https://h/r", "subdirectory": "sub", "vcs_info": {"vcs": "git", "commit_id": "abc"}}),
    ]
    monkeypatch.setattr(tool.md, "distributions", lambda: dists)
    monkeypatch.setattr(tool.md, "distribution", lambda n: next(d for d in dists if d.metadata["Name"] == n))
    monkeypatch.setattr(tool, "BACKUPS", tmp_path)
    assert tool.save_packages().read_text().splitlines() == [
        "-e /home/x/old plugin", "mouse @ git+https://h/r@abc#subdirectory=sub", "numpy==0.2.0",
    ]


def test_programs_of_this_environment_are_found() -> None:
    child = subprocess.Popen([sys.executable, "-c", "print('up', flush=True); input()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        child.stdout.readline()
        assert any(line.startswith(f"{child.pid} ") for line in tool.users_of_environment())
    finally:
        child.communicate(b"\n")


def test_bump_pins_the_commit_of_a_tag(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "one")
    run("-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v1", "-m", "v1")
    pins = tmp_path / "components.toml"
    pins.write_text(f'[mouse]\ndist = "m"\nrepo = "{repo}"\nref = "{"0" * 40}"\nsubdir = "."\n')
    monkeypatch.setattr(tool, "COMPONENTS", pins)
    assert tool.bump("mouse", "v1") == 0
    assert tool.component("mouse")["ref"] == run("rev-parse", "HEAD")
    with pytest.raises(SystemExit):
        tool.bump("mouse", "no-such-tag")
