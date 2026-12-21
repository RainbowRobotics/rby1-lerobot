"""Policy class of ``rby1_groot``: lerobot's GR00T N1.7 model, unchanged."""

from __future__ import annotations

from lerobot.policies.groot.modeling_groot import GrootPolicy

from .configuration_rby1_groot import Rby1GrootConfig


class Rby1GrootPolicy(GrootPolicy):
    """Change model behaviour by overriding ``GrootPolicy`` methods here."""

    config_class = Rby1GrootConfig
    name = "rby1_groot"
