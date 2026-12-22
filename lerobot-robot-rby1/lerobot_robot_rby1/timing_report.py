"""``rby1-timing-report``: how far apart camera frames and joint states are.

Reads a folder written with ``--robot.timing_log_dir``. Needs no robot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .timing_log import load_session

# rby1-sdk reports 999 s or 12 h when a joint has no update time.
MISSING_AGE_NS = 999 * 10**9


def _stats(values_ns: np.ndarray) -> dict[str, float] | None:
    if len(values_ns) == 0:
        return None
    ms = np.asarray(values_ns, dtype=np.float64) / 1e6
    p50, p95 = np.percentile(ms, [50, 95])
    return {"n": len(ms), "p50": float(p50), "p95": float(p95), "max": float(ms.max())}


def _measured_ns(rows: np.ndarray) -> np.ndarray:
    """Robot timestamp of each state on this computer's perf_counter clock."""
    return rows["recv_ns"] - (rows["utc_ns"] - rows["robot_utc_ns"])


def summarize(path: str | Path) -> dict[str, Any]:
    """All durations in ms."""
    meta, states, obs = load_session(path)
    delay = states["utc_ns"] - states["robot_utc_ns"]
    ages = states["age_ns"]
    out: dict[str, Any] = {
        "states": len(states),
        "observations": len(obs),
        "state_interval": _stats(np.diff(states["recv_ns"])),
        "state_delay": _stats(delay),
        "joint_age": _stats(ages[(ages >= 0) & (ages < MISSING_AGE_NS)]),
        "joint_age_missing": int(((ages < 0) | (ages >= MISSING_AGE_NS)).sum()),
        "observation_interval": _stats(np.diff(obs["start_ns"])),
        "observation_duration": _stats(obs["end_ns"] - obs["start_ns"]),
        "state_delay_drift": None,
        "cameras": {},
        "camera_spread": None,
    }
    # The clocks are synced once, at connect: a drifting delay is a drifting clock.
    tenth = len(states) // 10
    if tenth >= 10:
        out["state_delay_drift"] = float(np.median(delay[-tenth:]) - np.median(delay[:tenth])) / 1e6

    stream = np.sort(_measured_ns(states))
    recorded = _measured_ns(obs)
    for i, name in enumerate(meta["camera_names"]):
        frame = obs["camera_ns"][:, i]
        known = frame > 0
        camera: dict[str, Any] = {
            "unknown_frames": int((~known).sum()),
            "frame_interval": _stats(np.diff(frame[known])),
            # What a dataset row pairs today, and what the logged stream allows.
            "recorded": _stats(np.abs(recorded[known] - frame[known])),
            "nearest": None,
        }
        if len(stream):
            inside = frame[known & (frame >= stream[0]) & (frame <= stream[-1])]
            after = np.clip(np.searchsorted(stream, inside), 1, max(len(stream) - 1, 1))
            if len(stream) > 1:
                camera["nearest"] = _stats(np.minimum(inside - stream[after - 1], np.abs(stream[after] - inside)))
        out["cameras"][name] = camera
    if len(meta["camera_names"]) > 1:
        frames = obs["camera_ns"][(obs["camera_ns"] > 0).all(axis=1)]
        out["camera_spread"] = _stats(np.ptp(frames, axis=1)) if len(frames) else None
    return out


def format_report(summary: dict[str, Any]) -> str:
    def row(label: str, stats: dict[str, float] | None) -> str:
        if stats is None:
            return f"{label:<44}{'-':>9}"
        return f"{label:<44}{stats['p50']:>9.2f}{stats['p95']:>9.2f}{stats['max']:>9.2f}{stats['n']:>9}"

    lines = [
        f"{'[ms]':<44}{'P50':>9}{'P95':>9}{'max':>9}{'n':>9}",
        row("joint state interval", summary["state_interval"]),
        row("joint state delay (robot -> this computer)", summary["state_delay"]),
        row("joint value age (time_since_last_update)", summary["joint_age"]),
        row("get_observation() interval", summary["observation_interval"]),
        row("get_observation() duration", summary["observation_duration"]),
    ]
    for name, camera in summary["cameras"].items():
        lines += [
            row(f"{name}: frame interval", camera["frame_interval"]),
            row(f"{name}: |state - frame|, as recorded", camera["recorded"]),
            row(f"{name}: |state - frame|, nearest state", camera["nearest"]),
        ]
    if len(summary["cameras"]) > 1:
        lines.append(row("spread between cameras in one row", summary["camera_spread"]))
    lines.append("")
    if summary["state_delay_drift"] is not None:
        lines.append(f"State delay, last tenth minus first tenth: {summary['state_delay_drift']:+.2f} ms")
    if summary["joint_age_missing"]:
        lines.append(f"Joint values without an update time: {summary['joint_age_missing']}")
    for name, camera in summary["cameras"].items():
        if camera["unknown_frames"]:
            lines.append(f"{name}: {camera['unknown_frames']} frames without a timestamp")
    lines.append("Frame times are taken after the frame was read, not at exposure.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rby1-timing-report", description=__doc__.splitlines()[0])
    parser.add_argument("session", help="folder written with --robot.timing_log_dir")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    summary = summarize(args.session)
    print(json.dumps(summary, indent=2) if args.json else format_report(summary))


if __name__ == "__main__":
    main()
