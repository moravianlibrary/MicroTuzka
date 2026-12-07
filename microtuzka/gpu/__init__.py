from __future__ import annotations


__all__ = ["GpuMicroTuzka"]


def __getattr__(name: str):
    if name == "GpuMicroTuzka":
        from .pipeline import GpuMicroTuzka
        return GpuMicroTuzka
    raise AttributeError(name)
