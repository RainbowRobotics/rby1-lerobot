"""Install this repository into the active Python environment, and show what is installed.

Used through the Makefile (``make install``, ``make doctor``); standard library only, so that
it runs before anything is installed. An installed package is kept when it satisfies the
requirements, so a torch that is new enough, for example, is not replaced.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ROOT / "components.toml"
PACKAGES = (
    "lerobot-robot-rby1",
    "lerobot-teleoperator-rby1",
    "lerobot-async-rby1",
    "lerobot-client-zmq",
    "lerobot-rby1-legacy",
)
COMMANDS = ("lerobot-teleoperate", "lerobot-record", "lerobot-replay", "lerobot-rollout")
PYTHONS = ((3, 12), (3, 13))
CPU_TORCH = "https://download.pytorch.org/whl/cpu"
BACKUPS = Path("~/.cache/rby1_lerobot").expanduser()


# ── What to install ─────────────────────────────────────────────────────────
def components() -> dict[str, dict[str, str]]:
    return tomllib.loads(COMPONENTS.read_text(encoding="utf-8"))


def component(name: str) -> dict[str, str]:
    known = components()
    if name not in known:
        sys.exit(f"Unknown component {name!r}; components.toml has: {', '.join(known)}.")
    return known[name]


def pinned(spec: dict[str, str]) -> str:
    return f"{spec['dist']} @ git+{spec['repo']}@{spec['ref']}#subdirectory={spec['subdir']}"


def dist_name(package: str) -> str:
    return tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"]


def lerobot_version() -> str:
    """The newest LeRobot release the plugins are tested with."""
    project = tomllib.loads((ROOT / PACKAGES[0] / "pyproject.toml").read_text(encoding="utf-8"))
    return max(project["tool"]["rby1-lerobot"]["lerobot-tested"], key=lambda v: tuple(map(int, v.split("."))))


def requirements(chosen: list[str], machine: str, python: tuple[int, int]) -> list[str]:
    """Arguments of one ``pip install``, so that the resolver sees everything at once."""
    args = [
        f"lerobot[core_scripts,remote]=={lerobot_version()}",
        # lerobot also accepts 4.8, which does not work with huggingface-hub 2.
        "datasets>=5.2",
        # lerobot 0.7.1 says 2.7, but lerobot-record and lerobot-rollout stop at import before 2.10:
        # its policies use a torch.compile option that is new there.
        "torch>=2.10",
    ]
    if machine != "aarch64":
        args.append("pyrealsense2>=2.55.1.6486,<2.57")
    elif python == (3, 12):  # not on PyPI for ARM64
        args += [str(wheel) for wheel in sorted(ROOT.glob("pyrealsense2-*aarch64.whl"))]
    for package in PACKAGES:
        args += ["-e", str(ROOT / package)]
    return args + [pinned(component(name)) for name in chosen]


def uses_cpu_torch(machine: str) -> bool:
    """The robot computers (Jetson) cannot use the CUDA build of PyPI, nor can a machine without an NVIDIA GPU."""
    return machine == "aarch64" or not Path("/proc/driver/nvidia/version").exists()


def pip_command(*args: str) -> list[str]:
    if importlib.util.find_spec("pip"):
        return [sys.executable, "-m", "pip", *args]
    if uv := shutil.which("uv"):  # an environment made by uv has no pip
        return [uv, "pip", args[0], "--python", sys.executable, *args[1:]]
    sys.exit(f"Neither pip nor uv is available for {sys.executable}.")


# ── State of the environment ────────────────────────────────────────────────
def installed(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def source(name: str) -> tuple[str, str]:
    """``("editable", folder)``, ``("git", commit)`` or ``("index", "")``: where the package came from."""
    text = md.distribution(name).read_text("direct_url.json")
    info = json.loads(text) if text else {}
    if info.get("dir_info", {}).get("editable"):
        return "editable", unquote(urlparse(info["url"]).path)
    if commit := info.get("vcs_info", {}).get("commit_id"):
        return "git", commit
    return "index", ""


def save_packages() -> Path:
    """Write the installed packages as a requirements file (``pip freeze`` would clone editable ones again)."""
    lines = []
    for dist in md.distributions():
        name = dist.metadata["Name"]
        kind, where = source(name)
        if kind == "editable":
            lines.append(f"-e {where}")
        elif kind == "git":
            info = json.loads(dist.read_text("direct_url.json"))
            sub = f"#subdirectory={info['subdirectory']}" if info.get("subdirectory") else ""
            lines.append(f"{name} @ git+{info['url']}@{where}{sub}")
        else:
            lines.append(f"{name}=={dist.version}")
    BACKUPS.mkdir(parents=True, exist_ok=True)
    path = BACKUPS / f"{Path(sys.prefix).name}-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    path.write_text("\n".join(sorted(set(lines), key=str.lower)) + "\n", encoding="utf-8")
    return path


def users_of_environment() -> list[str]:
    """Other processes that run with this environment's Python, as ``pid command``."""
    prefix, found = os.path.realpath(sys.prefix) + os.sep, []
    skip = {os.getpid(), os.getppid()}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            words = (proc / "cmdline").read_bytes().split(b"\0")
            runs_here = os.path.realpath(proc / "exe").startswith(prefix) or words[0].decode().startswith(prefix)
        except OSError:
            continue  # ended, or of another user
        if runs_here and int(proc.name) not in skip:
            found.append(f"{proc.name} {b' '.join(words).decode(errors='replace').strip()[:150]}")
    return found


def git(*args: str, cwd: Path = ROOT) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def check_python() -> None:
    if sys.version_info[:2] not in PYTHONS:
        sys.exit(f"Python 3.12 or 3.13 is needed; {sys.executable} is {platform.python_version()}.")
    prefix = Path(sys.prefix)
    conda_env = (prefix / "conda-meta").is_dir() and not (prefix / "condabin").is_dir()  # base has both
    if sys.prefix == sys.base_prefix and not conda_env:
        sys.exit(f"{sys.executable} is not in an environment of its own. Run `conda activate lerobot` first.")


# ── Commands ────────────────────────────────────────────────────────────────
def install(chosen: list[str], dry_run: bool, force: bool) -> int:
    check_python()
    if (busy := users_of_environment()) and not (force or dry_run):
        print("Programs are running with this environment (a robot client?):", *busy, sep="\n  ")
        print("Replacing packages under them can break them. Stop them, or run again with FORCE=1.")
        return 1
    machine = platform.machine()
    args = requirements(chosen, machine, sys.version_info[:2])
    env = dict(os.environ)
    if uses_cpu_torch(machine):
        # "+cpu" builds sort above the plain ones; an installed torch that is new enough is kept.
        env["UV_TORCH_BACKEND"] = "cpu"
        env["PIP_EXTRA_INDEX_URL"] = f"{env.get('PIP_EXTRA_INDEX_URL', '')} {CPU_TORCH}".strip()
    if not dry_run:
        print(f"To go back: pip install --no-deps -r {save_packages()}")
    command = pip_command("install", *(["--dry-run"] if dry_run else []), *args)
    print("+", " ".join(command), flush=True)
    if code := subprocess.run(command, env=env).returncode:
        return code
    # A new process: this one has the metadata of before.
    return 0 if dry_run else subprocess.run([sys.executable, __file__, "doctor"]).returncode


class Report:
    def __init__(self) -> None:
        self.failed = False

    def ok(self, text: str) -> None:
        print(f"  ok    {text}")

    def warn(self, text: str) -> None:
        print(f"  warn  {text}")

    def fail(self, text: str) -> None:
        self.failed = True
        print(f"  FAIL  {text}")


def doctor() -> int:
    report = Report()
    print(f"Environment  {sys.prefix} (Python {platform.python_version()}, {platform.machine()})")
    head, changes = git("log", "-1", "--format=%h %cs"), git("status", "--porcelain")
    print(f"Repository   {ROOT} ({git('branch', '--show-current')} {head}{', with local changes' if changes else ''})")
    print(f"Disk         {shutil.disk_usage(sys.prefix).free / 1e9:.1f} GB free")

    print("Packages")
    want = lerobot_version()
    if (have := installed("lerobot")) is None:
        report.fail("lerobot is not installed: run `make install`")
    else:
        kind, where = source("lerobot")
        (report.ok if have == want else report.fail)(
            f"lerobot {have}" + (f" ({where or kind})" if kind != "index" else "") + ("" if have == want else f", tested with {want}")
        )
    for package in PACKAGES:
        name = dist_name(package)
        if installed(name) is None:
            report.fail(f"{name} is not installed: run `make install`")
        elif source(name) != ("editable", str(ROOT / package)):
            report.fail(f"{name} {installed(name)} comes from {source(name)[1] or 'elsewhere'}, not from this repository")
        else:
            report.ok(f"{name} {installed(name)}")
    for name in ("rby1-sdk", "torch", "pyrealsense2"):
        (report.ok if installed(name) else report.warn)(f"{name} {installed(name) or 'is not installed'}")
    for name, spec in components().items():
        if (have := installed(spec["dist"])) is None:
            report.ok(f"{name}: not installed (optional, WITH={name})")
            continue
        kind, where = source(spec["dist"])
        if (kind, where) == ("git", spec["ref"]):
            report.ok(f"{name} {have}, the pinned commit")
        elif kind == "editable":
            report.warn(f"{name} {have}: editable copy {where} at {git('rev-parse', '--short', 'HEAD', cwd=Path(where)) or '?'}, "
                        f"pinned is {spec['ref'][:7]}")
        else:
            report.warn(f"{name} {have} at {where[:7] or 'an unknown commit'}, pinned is {spec['ref'][:7]}")
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name and source(name)[0] == "editable" and not Path(source(name)[1]).is_dir():
            report.fail(f"{name} is an editable install of {source(name)[1]}, which does not exist (pip uninstall {name})")
    done = subprocess.run(pip_command("check"), capture_output=True, text=True)
    if done.returncode:
        for line in (done.stdout + done.stderr).strip().splitlines():
            if re.search(r"has requirement|requires", line):
                report.warn(line)

    print("Use")
    if inherited := os.environ.get("PYTHONPATH"):
        report.warn(f"PYTHONPATH={inherited}: packages found there win over the installed ones")
    try:
        plugins = importlib.import_module("lerobot.utils.import_utils")
        plugins.register_third_party_plugins()
        robots = importlib.import_module("lerobot.robots.config").RobotConfig.get_known_choices()
        teleops = importlib.import_module("lerobot.teleoperators.config").TeleoperatorConfig.get_known_choices()
        for kind, found, needed in (
            ("robot", robots, ["rby1"]),
            ("teleop", teleops, ["rby1_leader_arm", "rby1_vr", "rby1_vr_wholebody"]),
        ):
            missing = [n for n in needed if n not in found]
            (report.fail if missing else report.ok)(
                f"--{kind}.type: " + (f"{missing} not found" if missing else ", ".join(needed))
            )
        client = importlib.import_module("lerobot.async_inference.robot_client")
        report.ok(f"python -m lerobot.async_inference.robot_client runs {client.__file__}")
    except Exception as e:  # noqa: BLE001 - whatever breaks here breaks the commands
        report.fail(f"loading the plugins: {type(e).__name__}: {e}")
    else:
        check_commands(report)
        check_robot_settings(report)
    print("Something does not fit (FAIL above)." if report.failed else "Ready.")
    return int(report.failed)


def check_commands(report: Report) -> None:
    """Import what the commands run: an installed package can still be one that they cannot use.

    Each in a process of its own: after a failed import, a second one in the same process can pass.
    """
    modules = {command: f"lerobot.scripts.{command.replace('-', '_')}" for command in COMMANDS}
    started = {
        command: subprocess.Popen([sys.executable, "-c", f"import {module}"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        for command, module in modules.items()
    }
    good = []
    for command, process in started.items():
        errors = process.communicate()[1].strip().splitlines()
        if process.returncode:
            report.fail(f"{command} does not start: {errors[-1][:150] if errors else f'exit code {process.returncode}'}")
        else:
            good.append(command)
    if good:
        report.ok(f"{', '.join(good)} can be started")


def check_robot_settings(report: Report) -> None:
    settings = importlib.import_module("lerobot_robot_rby1.robot_defaults")
    path = settings.config_path()
    if not path.is_file():
        report.warn(f"{path} does not exist: this computer uses the built-in cameras (none), ready pose and gains")
        return
    try:
        config = importlib.import_module("lerobot_robot_rby1").Rby1Config()
    except Exception as e:  # noqa: BLE001 - the message names the wrong option
        report.fail(f"{path}: {e}")
        return
    report.ok(f"{path}: action_mode {config.action_mode}, cameras {', '.join(config.cameras) or 'none'}")


def dev(name: str) -> int:
    spec = component(name)
    folder = ROOT / "third_party" / spec["repo"].rstrip("/").rsplit("/", 1)[1]
    if not folder.exists():
        subprocess.run(["git", "clone", spec["repo"], str(folder)], check=True)
        subprocess.run(["git", "-C", str(folder), "switch", "-c", "pinned", spec["ref"]], check=True)
    check_python()
    return subprocess.run(pip_command("install", "-e", str(folder / spec["subdir"]))).returncode


def bump(name: str, ref: str) -> int:
    spec = component(name)
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        # A tag or branch: the commit is what gets pinned ("^{}" is the commit of an annotated tag).
        listed = subprocess.run(["git", "ls-remote", spec["repo"], ref, f"{ref}^{{}}"], check=True, capture_output=True, text=True)
        lines = listed.stdout.split("\n")[:-1]
        if not ref or not lines:
            sys.exit(f"REF={ref!r}: give a full commit id, a tag or a branch of {spec['repo']}.")
        ref = lines[-1].split()[0]
    text = COMPONENTS.read_text(encoding="utf-8")
    COMPONENTS.write_text(text.replace(spec["ref"], ref), encoding="utf-8")
    print(f"{name}: {spec['ref'][:7]} -> {ref[:7]}. Run `make install WITH={name}` and the tests before committing.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("install")
    p.add_argument("--with", dest="chosen", action="append", default=[], metavar="COMPONENT")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    commands.add_parser("doctor")
    commands.add_parser("dev").add_argument("name")
    p = commands.add_parser("bump")
    p.add_argument("name")
    p.add_argument("ref")
    args = parser.parse_args()
    if args.command == "install":
        return install(args.chosen, args.dry_run, args.force)
    if args.command == "doctor":
        return doctor()
    return dev(args.name) if args.command == "dev" else bump(args.name, args.ref)


if __name__ == "__main__":
    sys.exit(main())
