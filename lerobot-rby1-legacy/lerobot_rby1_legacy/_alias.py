"""Serve ``lerobot.async_inference`` from ``lerobot_async_inference``.

Installed by lerobot_rby1_legacy.pth at Python startup, so it imports only the
standard library. The old names resolve to the same module objects as the new
ones, and nothing is written into lerobot's own installation.
"""

import importlib
import importlib.machinery
import importlib.util
import sys

OLD, NEW = "lerobot.async_inference", "lerobot_async_inference"
# Old modules that are not in lerobot_async_inference under the same name.
MOVED = {
    f"{OLD}.policy_server": "lerobot_rby1_legacy.policy_server",
    f"{OLD}.robot_client_kgs": f"{NEW}.robot_client_demo",
}


class _AliasLoader:
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self._spec  # the import system replaced it with the alias's spec

    # "python -m <old name>" runs the target's code instead of importing the module.
    def get_code(self, fullname):
        return importlib.util.find_spec(self.target).loader.get_code(self.target)


class _AliasFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != OLD and not fullname.startswith(f"{OLD}."):
            return None
        if fullname == OLD:
            if importlib.machinery.PathFinder.find_spec(fullname, path) is not None:
                return None  # a lerobot that still has async_inference
        elif getattr(sys.modules.get(OLD), "__name__", None) != NEW:
            return None
        new = MOVED.get(fullname, NEW + fullname[len(OLD):])
        found = importlib.util.find_spec(new)
        if found is None:
            return None
        spec = importlib.machinery.ModuleSpec(
            fullname, _AliasLoader(new), origin=found.origin, is_package=found.submodule_search_locations is not None
        )
        spec.has_location = found.has_location
        return spec


def install() -> None:
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        # First: the path finder would load a second copy of a submodule from the package's folder.
        sys.meta_path.insert(0, _AliasFinder())
