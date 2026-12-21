"""LeRobot policy plugin for the RB-Y1.

Importing the package registers ``--policy.type=rby1_groot``. lerobot resolves the
rest by naming convention from the config's module: ``configuration_X`` ->
``modeling_X.<Name>Policy`` and ``processor_X.make_<type>_pre_post_processors``.
"""

from .configuration_rby1_groot import Rby1GrootConfig

__all__ = ["Rby1GrootConfig"]
