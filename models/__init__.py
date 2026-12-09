"""Univariate probabilistic benchmark models.

All forecasters share one call,

    forecast(y, h)  ->  Series of predictive quantiles for y_{t+h}

on the QUANTILES grid in config.toml, so they are interchangeable at an origin.

    quantile_ar          direct quantile AR - distribution-free and conditional
    chronos3              pretrained foundation model, zero-shot, measured against quantile_ar
    sundial               pretrained foundation model, zero-shot, measured against quantile_ar
    timesfm               pretrained foundation model, zero-shot, measured against quantile_ar
    moirai                pretrained foundation model, zero-shot, measured against quantile_ar
    timestral             pretrained foundation model, zero-shot, measured against quantile_ar
    t0gamma               pretrained foundation model, zero-shot, measured against quantile_ar

Each is *direct*: horizon h gets its own mapping from the origin's information
set to y_{t+h}, never a recursive unrolling.
"""

from .qar import quantile_ar

__all__ = ["chronos3", "moirai", "quantile_ar", "sundial",
           "t0gamma", "timesfm", "timestral"]


def __getattr__(name):
    """Import the foundation models lazily so their heavy deps (torch etc.)
    are only required when the model is actually used."""

    if name == "chronos3":
        from .chronos3 import chronos3
        return chronos3
    if name == "sundial":
        from .sundial import sundial
        return sundial
    if name == "timesfm":
        from .timesfm import timesfm
        return timesfm
    if name == "moirai":
        from .moirai import moirai
        return moirai
    if name == "timestral":
        from .timestral import timestral
        return timestral
    if name == "t0gamma":
        from .t0gamma import t0gamma
        return t0gamma
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    