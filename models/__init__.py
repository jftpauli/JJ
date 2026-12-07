"""Univariate probabilistic benchmark models.

All three forecasters share one call,

    forecast(y, h)  ->  Series of predictive quantiles for y_{t+h}

on the QUANTILES grid in config.toml, so they are interchangeable at an origin.

    historical_quantiles unconditional empirical quantiles - the climatological
                         reference a forecast must beat to show any skill
    quantile_ar          direct quantile AR - distribution-free and conditional
    chronos2             pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    chronos3              pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    sundial               pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    timesfm               pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    moirai                pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    timestral             pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against
    t0gamma               pretrained foundation model, zero-shot - the thing the
                         two benchmarks above exist to be measured against

Each is *direct*: horizon h gets its own mapping from the origin's information
set to y_{t+h}, never a recursive unrolling.
"""

from .historical_quantiles import historical_quantiles
from .qar import quantile_ar

__all__ = ["chronos2", "chronos3", "historical_quantiles", "moirai", "quantile_ar", "sundial",
           "t0gamma", "timesfm", "timestral"]


def __getattr__(name):
    """Import the foundation models lazily so their heavy deps (torch etc.)
    are only required when the model is actually used."""

    if name == "chronos2":
        from .chronos2 import chronos2
        return chronos2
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
    