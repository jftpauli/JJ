"""Chronos-3 - the pretrained time-series foundation model, zero-shot.

Amazon's Chronos-3 (Dec 2026), used as it ships: no fine-tuning, no text
conditioning. At each origin it sees the last LOOKBACK months of the
series' own past and emits the quantiles of y_{t+1..t+h} in one forward pass
(h = 12 is far below its 1024-step output), so the forecast for h is direct.

* **Every level scored here is native.** Chronos-3 forecasts 103 quantile
  levels from 0.001 to 0.999, which include the full QUANTILES grid in
  config.toml ([0.01, 0.05, ..., 0.95, 0.99]).
* **Output post-processing is switched off.** By default the pipeline clips
  forecasts at 0 for series with a non-negative context and rounds forecasts
  for integer-valued contexts; both are wrong for inflation and IP growth.
  Its other inference defaults (symmetric averaging, context upsampling for
  short histories) are kept; trend differencing stays off, as in `predict`.
* **Pre-training leakage is not controlled.** The training cutoff is
  2025-01-15, so the evaluation period overlaps the training data - the same
  caveat as for Chronos-2.

Deterministic: quantiles come from a quantile head, not sampled paths.
"""

import numpy as np
import pandas as pd

from config import LOOKBACK, QUANTILES

MODEL_ID = "amazon/chronos-3-base"

# never clip at 0 or round to integers (see above)
PREDICT_KWARGS = dict(clip_nonnegative=False, snap_integers=False)

_PIPELINES = {}


def load_pipeline(model_id=MODEL_ID, device="auto"):
    """The Chronos-3 pipeline for `model_id`, loaded once per process."""

    import torch
    from chronos import Chronos3Pipeline

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if (model_id, device) not in _PIPELINES:
        _PIPELINES[model_id, device] = Chronos3Pipeline.from_pretrained(model_id, device_map=device)

    return _PIPELINES[model_id, device]


def chronos3(y, h=12, lookback=LOOKBACK, quantiles=QUANTILES, model_id=MODEL_ID, device="auto"):
    """Forecast the quantiles of y_{t+h} from the end of the sample.

    Uses the last `lookback` observations, like the other foundation models.
    NaNs inside the history are passed through: Chronos-3 handles missing
    values natively.
    """

    y = pd.Series(y).astype(float).iloc[-lookback:]

    preds, _ = load_pipeline(model_id, device).predict_quantiles(
        [y.to_numpy()],
        prediction_length=int(h),
        quantile_levels=[float(tau) for tau in quantiles],
        **PREDICT_KWARGS,
    )

    # (n_variates=1, h, n_quantiles) -> the row for horizon h
    row = preds[0][0].to("cpu").numpy().astype(float)[int(h) - 1]

    return pd.Series(np.sort(row), index=quantiles, name="forecast")
