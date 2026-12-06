"""Compatibility shim: the renderer now lives in ``crystalvision.simulation.render``."""

from ..render import FFTCG1v1Render  # noqa: F401

__all__ = ["FFTCG1v1Render"]
