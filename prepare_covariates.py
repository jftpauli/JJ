"""Build monthly import-price-minus-CPI YoY covariates."""

from pathlib import Path

import pandas as pd
from config import FCI_COLUMN


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "covariates"
IMF_FILE = (
    SOURCE
    / "IMF_CTOT_monthly_import.csv"
)
UNEMPLOYMENT_FILE = (
    SOURCE
    / "OECD_monthly_unemployment.csv"
)
FCI_FILE = SOURCE / "FCIs_ABV_IMFER_v4-FCIs.csv"
CPI_FILE = ROOT / "data" / "OECD_cpi_yoy_latest_monthly_panel.csv"
OUTPUT = ROOT / "data" / "monthly_covariates.csv"
START = pd.Timestamp("1990-01-01")


def load_import_price_yoy():
    """Load the monthly commodity import-price index and convert it to YoY."""

    frame = pd.read_csv(IMF_FILE, low_memory=False)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["import_price_index"] = pd.to_numeric(
        frame["import_price_index"], errors="coerce"
    )
    frame = frame[["country", "date", "import_price_index"]].copy()
    frame = frame.dropna(subset=["country", "date", "import_price_index"])
    if frame.empty:
        raise ValueError("No monthly commodity import-price series found.")

    long = frame.sort_values(["country", "date"])
    if long.duplicated(["country", "date"]).any():
        raise ValueError("IMF CTOT source contains duplicate country-month rows")

    long["import_price_index_yoy"] = (
        long.groupby("country")["import_price_index"]
        .pct_change(12)
        .mul(100)
    )
    return long[
        ["country", "date", "import_price_index_yoy"]
    ].dropna(subset=["import_price_index_yoy"])


def load_cpi_yoy():
    """Load OECD CPI YoY values for all countries in the CPI panel."""

    frame = pd.read_csv(CPI_FILE)
    frame["date"] = pd.to_datetime(frame["TIME_PERIOD"], errors="raise")
    frame = frame.drop(columns="TIME_PERIOD")
    long = frame.melt(
        id_vars=["date"],
        var_name="country",
        value_name="cpi_yoy",
    )
    long["cpi_yoy"] = pd.to_numeric(long["cpi_yoy"], errors="coerce")
    long["cpi_yoy"] = long["cpi_yoy"].replace(
        [float("inf"), float("-inf")], pd.NA
    )
    return long.dropna(subset=["cpi_yoy"])


def load_unemployment_gap():
    """Load monthly unemployment and estimate the HP natural-rate proxy."""

    from statsmodels.tsa.filters.hp_filter import hpfilter

    frame = pd.read_csv(UNEMPLOYMENT_FILE, low_memory=False)
    frame["date"] = pd.to_datetime(frame["TIME_PERIOD"], format="%Y-%m")
    frame["unemployment"] = pd.to_numeric(
        frame["OBS_VALUE"], errors="coerce"
    )
    frame = frame[
        ["REF_AREA", "date", "unemployment"]
    ].rename(columns={"REF_AREA": "country"})
    frame = frame.dropna(subset=["unemployment"])
    frame = frame.sort_values(["country", "date"])

    if frame.duplicated(["country", "date"]).any():
        raise ValueError("OECD unemployment source contains duplicate country-month rows")

    result = []
    for country, group in frame.groupby("country", sort=True):
        gap = group.set_index("date")[["unemployment"]].asfreq("MS")
        unemployment_for_filter = gap["unemployment"].interpolate(
            method="time", limit_area="inside"
        )
        _, trend = hpfilter(unemployment_for_filter, lamb=129600)
        gap["natural_unemployment"] = trend
        gap["unemployment_gap"] = (
            gap["unemployment"] - gap["natural_unemployment"]
        )
        gap["country"] = country
        result.append(gap.reset_index())

    return pd.concat(result, ignore_index=True)[
        [
            "date",
            "country",
            "unemployment",
            "natural_unemployment",
            "unemployment_gap",
        ]
    ]


def load_financial_conditions():
    """Load the configured monthly FCI for all countries."""

    frame = pd.read_csv(FCI_FILE)
    if FCI_COLUMN not in frame.columns:
        raise ValueError(f"FCI file does not contain configured column {FCI_COLUMN}")

    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    frame = frame[["iso_alpha3", "date", FCI_COLUMN]].copy()
    frame = frame.rename(columns={"iso_alpha3": "country"})
    if frame.duplicated(["country", "date"]).any():
        raise ValueError("FCI source contains duplicate country-month rows")
    frame[FCI_COLUMN] = pd.to_numeric(frame[FCI_COLUMN], errors="coerce")
    return frame


def build_panel():
    """Construct import-price and unemployment covariates by country and month."""

    import_prices = load_import_price_yoy()
    cpi = load_cpi_yoy()
    unemployment = load_unemployment_gap()
    financial_conditions = load_financial_conditions()
    panel = import_prices.merge(
        cpi,
        on=["country", "date"],
        how="inner",
        validate="one_to_one",
    )
    panel = panel.merge(
        unemployment,
        on=["country", "date"],
        how="left",
        validate="one_to_one",
    )
    panel = panel.merge(
        financial_conditions,
        on=["country", "date"],
        how="left",
        validate="one_to_one",
    )
    panel = panel.loc[panel["date"] >= START].copy()
    panel["import_minus_cpi"] = (
        panel["import_price_index_yoy"] - panel["cpi_yoy"]
    )
    panel = panel.sort_values(["country", "date"])
    panel["lagged_cpi_12m_avg"] = (
        panel.groupby("country")["cpi_yoy"]
        .transform(lambda values: values.rolling(12, min_periods=12).mean().shift(1))
    )
    return panel[
        [
            "date",
            "country",
            "import_price_index_yoy",
            "cpi_yoy",
            "import_minus_cpi",
            "unemployment",
            "natural_unemployment",
            "unemployment_gap",
            "lagged_cpi_12m_avg",
            FCI_COLUMN,
        ]
    ]


def main():
    panel = build_panel()
    panel.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(
        f"Saved {len(panel)} country-month rows "
        f"to {OUTPUT}"
    )


if __name__ == "__main__":
    main()
