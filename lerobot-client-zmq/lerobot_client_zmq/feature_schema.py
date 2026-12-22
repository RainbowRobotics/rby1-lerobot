"""Ordered physical feature schema read from LeRobot meta/info.json."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class FeatureSchema:
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    fps: float | None = None
    camera_shapes: tuple[tuple[str, tuple[int, ...]], ...] = ()

    def __post_init__(self):
        for label, names in (("state", self.state_names), ("action", self.action_names)):
            if not names or any(not isinstance(n, str) or not n.strip() for n in names):
                raise ValueError(f"Invalid {label} feature names: {names}")
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate {label} feature names: {names}")

    @property
    def state_dim(self):
        return len(self.state_names)

    @property
    def action_dim(self):
        return len(self.action_names)

    @classmethod
    def from_meta(cls, path: str | Path):
        info = json.loads(Path(path).expanduser().read_text())
        features = info["features"]

        def names(key):
            f = features[key]
            n = f.get("names")
            shape = f.get("shape")
            if not isinstance(n, list) or shape != [len(n)]:
                raise ValueError(f"Expected ordered names and 1D shape for {key}: {f}")
            return tuple(n)

        cameras = tuple(
            (key.removeprefix("observation.images."), tuple(f["shape"]))
            for key, f in features.items()
            if key.startswith("observation.images.") and f.get("dtype") in ("video", "image")
        )
        fps = float(info["fps"])
        if not 0 < fps < float("inf"):
            raise ValueError(f"Invalid dataset fps: {fps}")
        return cls(names("observation.state"), names("action"), fps, cameras)
