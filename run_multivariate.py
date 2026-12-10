"""Multivariate pipeline: rolling-origin quantile forecasts of CPI and IPI with
past-only covariates
-> results/lookback_<n>/multivariate/<model>_<indicator>_forecasts.csv, once per
window in LOOKBACKS

Models: chronos3, t0gamma, timestral (zero-shot, FCI as covariate) and qar
(quantile AR plus FCI lags) as the benchmark. See models/multivariate.py.

The output files have the same layout as results/lookback_<n>/<model>_<indicator>_forecasts.csv,
so the univariate runs with the same window are the natural "without covariates" comparison.
For CPI, covariates are each country's unemployment, import prices minus CPI (YoY), and
the FCI. IPI uses only the FCI.

Usage:
    python run_multivariate.py                 # all models, each in its own venv
    python run_multivariate.py qar chronos3    # a subset
    python run_multivariate.py --worker <model>   # internal: one model, current interpreter
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

from config import COUNTRIES, DATA_PATHS, FCI_COLUMN, INDICATORS, LOOKBACKS, RESULTS_PATH, results_dir

COVARIATE_PATH = Path(__file__).resolve().parent / "data" / "monthly_covariates.csv"
CPI_COVARIATES = [
    FCI_COLUMN,
    "unemployment",
    "import_minus_cpi",  # import price index YoY minus CPI YoY
]

MODEL_NAMES = ["qar", "chronos3", "t0gamma", "timestral"]

FORECASTERS = {
    "qar": "qar_x",
    "chronos3": "chronos3_x",
    "t0gamma": "t0gamma_x",
    "timestral": "timestral_x",
}


def load_fci(column=FCI_COLUMN):
    """Load the FCI as a monthly panel: one column per country (ISO alpha-3)."""

    fci = pd.read_csv(DATA_PATHS["fci"], usecols=["date", "iso_alpha3", column])
    fci["date"] = pd.to_datetime(fci["date"], format="%m/%d/%Y")
    return fci.pivot(index="date", columns="iso_alpha3", values=column).sort_index()


def load_covariates():
    """Load the compiled monthly covariate panel as {country: date-indexed frame}.

    Interior gaps (e.g. USA unemployment 2025-10) are forward-filled with the
    last known value, so no future data enters and QAR-X never drops the
    origin row.
    """

    covariates = pd.read_csv(COVARIATE_PATH, parse_dates=["date"])
    return {
        country: group.drop(columns="country").set_index("date").sort_index().ffill()
        for country, group in covariates.groupby("country")
    }


def worker(model_name):
    from forecast_worker import country_forecasts, print_progress
    import models.multivariate as mv

    f = getattr(mv, FORECASTERS[model_name])
    fci = load_fci()
    covariates = load_covariates()
    for lookback, indicator in ((lb, ind) for lb in LOOKBACKS for ind in INDICATORS):
        out_path = results_dir(lookback) / "multivariate"
        out_path.mkdir(parents=True, exist_ok=True)
        panel = pd.read_csv(DATA_PATHS[indicator], index_col=0, parse_dates=True)[COUNTRIES]

        results = {}
        for i, c in enumerate(panel, start=1):
            covariate_names = CPI_COVARIATES if indicator == "cpi" else [FCI_COLUMN]
            print_progress(f"{model_name}+covariates/{indicator} lookback={lookback}", i, len(panel.columns))

            x = pd.DataFrame(index=panel[c].index)
            x[FCI_COLUMN] = fci[c].reindex(panel[c].index)
            if indicator == "cpi":
                x = x.join(covariates[c][CPI_COVARIATES[1:]], how="left")

            x = x[covariate_names]
            # backtest hands the forecaster y up to the origin; x is cut to the same dates
            forecast = lambda y, h, x=x, lookback=lookback: f(y, x.reindex(y.index), h=h, lookback=lookback)
            results[c] = country_forecasts(forecast, panel[c])

        results = {c: r for c, r in results.items() if not r.empty}
        path = out_path / f"{model_name}_{indicator}_forecasts.csv"
        pd.concat(results, names=["country", "origin"]).to_csv(path, float_format="%.6f")
        print("saved", path)


def main(model_names):
    from run_forecasts import VENVS, child_env

    status = {}
    for i, name in enumerate(model_names, start=1):
        python_exe = VENVS.get(name) or sys.executable
        print(f"[{i}/{len(model_names)}] running {name}+fci ({python_exe})", flush=True)
        code = subprocess.run(
            [str(python_exe), __file__, "--worker", name], cwd=RESULTS_PATH.parent, env=child_env(python_exe)
        ).returncode
        status[name] = code
        print(f"[{i}/{len(model_names)}] {name}: {'ok' if code == 0 else f'FAILED (exit {code})'}", flush=True)

    print("\nsummary:")
    for name, code in status.items():
        print(f"  {name}: {'ok' if code == 0 else f'FAILED (exit {code})'}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--worker"]:
        worker(args[1])
    else:
        unknown = set(args) - set(FORECASTERS)
        if unknown:
            sys.exit(f"unknown model(s): {sorted(unknown)}; choose from {MODEL_NAMES}")
        main(args or MODEL_NAMES)
