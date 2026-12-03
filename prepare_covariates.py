"""Build a monthly US/EU covariate panel from the local source files."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "covariates"
OUTPUT = ROOT / "data" / "monthly_covariates.csv"
START = pd.Timestamp("1990-01-01")


def quarterly_to_monthly(frame, quarter):
    """Repeat each quarterly observation in all three months of its quarter."""

    frame = frame.copy()
    frame["date"] = quarter.dt.to_timestamp()
    frames = []
    for offset in range(3):
        monthly = frame.copy()
        monthly["date"] = monthly["date"] + pd.DateOffset(months=offset)
        frames.append(monthly)
    return pd.concat(frames, ignore_index=True)


def load_ecb():
    frame = pd.read_csv(SOURCE / "ECB Data Portal_20261116151455.csv")
    if len(frame.columns) != 3:
        raise ValueError("ECB file must have date, quarter and one value column")
    frame = frame.rename(columns={
        frame.columns[2]: "longtermexpectation"
    })
    quarter = pd.PeriodIndex(frame.pop("TIME PERIOD"), freq="Q").to_series(
        index=frame.index
    )
    return quarterly_to_monthly(frame[["longtermexpectation"]], quarter)


def load_us_inflation():
    frame = pd.read_excel(SOURCE / "Inflation.xlsx", sheet_name="INFLATION")
    year = pd.to_numeric(frame["YEAR"], errors="raise")
    quarter_number = pd.to_numeric(frame["QUARTER"], errors="raise")
    quarter = pd.PeriodIndex.from_fields(
        year=year, quarter=quarter_number, freq="Q"
    ).to_series(index=frame.index)
    frame["longtermexpectation"] = pd.to_numeric(
        frame["INFCPI10YR"], errors="raise"
    )
    return quarterly_to_monthly(frame[["longtermexpectation"]], quarter)


def load_ir():
    frame = pd.read_csv(SOURCE / "IR.csv")
    frame["date"] = pd.to_datetime(frame["observation_date"], errors="raise")
    return frame.rename(columns={"IR": "import_price_index"})[
        ["date", "import_price_index"]
    ]


def load_eu_import_prices():
    frame = pd.read_csv(SOURCE / "ECB Data Portal_20261116173051.csv")
    if len(frame.columns) != 3:
        raise ValueError("ECB import price file must have date, period and one value column")
    frame["date"] = pd.to_datetime(frame["DATE"], errors="raise").dt.to_period(
        "M"
    ).dt.to_timestamp()
    return frame.rename(columns={frame.columns[2]: "import_price_index"})[
        ["date", "import_price_index"]
    ]


def load_eu_unemployment():
    frame = pd.read_csv(SOURCE / "une_rt_m__custom_24334925_linear.csv")
    frame = frame[
        frame["geo"].str.startswith("European Union - 27 countries")
        & (frame["s_adj"] == "Seasonally adjusted data, not calendar adjusted data")
    ].copy()
    frame["date"] = pd.to_datetime(frame["TIME_PERIOD"], format="%Y-%m")
    return frame.rename(columns={"OBS_VALUE": "unemployment"})[
        ["date", "unemployment"]
    ]


def load_us_unemployment():
    frame = pd.read_csv(SOURCE / "UNRATE.csv")
    frame["date"] = pd.to_datetime(frame["observation_date"], errors="raise")
    return frame.rename(columns={"UNRATE": "unemployment"})[
        ["date", "unemployment"]
    ]


def build_panel():
    sources = [
        ("EU", load_ecb()),
        ("EU", load_eu_import_prices()),
        ("EU", load_eu_unemployment()),
        ("US", load_us_inflation()),
        ("US", load_ir()),
        ("US", load_us_unemployment()),
    ]
    prepared = []
    for region, frame in sources:
        if frame.empty or frame["date"].isna().any():
            raise ValueError(f"{region} covariate source has no valid dates")
        if frame["date"].duplicated().any():
            raise ValueError(f"{region} covariate source has duplicate months")
        if not (frame["date"].dt.day == 1).all():
            raise ValueError(f"{region} covariate dates must be month starts")
        prepared.append((region, frame.set_index("date").sort_index()))

    end = max(frame.index.max() for _, frame in prepared)
    dates = pd.date_range(START, end, freq="MS")
    if dates.empty:
        raise ValueError("No covariate observations on or after panel start")

    panels = []
    for region in ("US", "EU"):
        panel = pd.DataFrame(index=dates)
        for source_region, frame in prepared:
            if source_region == region:
                panel = panel.join(frame, how="left")
        panel.index.name = "date"
        panel.insert(0, "region", region)
        panels.append(panel.reset_index())
    return pd.concat(panels, ignore_index=True).sort_values(
        ["date", "region"]
    )[["date", "region", "longtermexpectation", "unemployment", "import_price_index"]]


def main():
    panel = build_panel()
    panel.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(panel)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
