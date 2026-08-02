"""Data loading, standardization, validation, and missingness handling for TRI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample" / "sample_tri_dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "tri_processed_dataset.csv"
MISSINGNESS_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "missingness_report.csv"

NUMERIC_COLUMNS = [
    "year",
    "neet_rate_15_24_pct",
    "youth_unemployment_pct",
    "labor_force_participation_pct",
    "inflation_pct",
    "gdp_per_capita_usd",
    "poverty_headcount_pct",
    "secondary_school_enrollment_pct",
    "urban_population_pct",
    "dependency_ratio_pct",
    "social_protection_spend_pct_gdp",
    "informal_employment_pct",
]

REQUIRED_COLUMNS = [
    "country",
    "region",
    "year",
    "data_source_note",
    *NUMERIC_COLUMNS[1:],
]

WDI_COUNTRIES = [
    "AFG",
    "BGD",
    "IND",
    "NPL",
    "PAK",
    "LKA",
    "KHM",
    "IDN",
    "PHL",
    "VNM",
    "EGY",
    "MAR",
    "ETH",
    "GHA",
    "KEN",
    "MWI",
    "MOZ",
    "NGA",
    "RWA",
    "SEN",
    "ZAF",
    "TZA",
    "UGA",
    "ZMB",
]

WDI_INDICATORS = {
    "neet_rate_15_24_pct": "SL.UEM.NEET.ZS",
    "youth_unemployment_pct": "SL.UEM.1524.ZS",
    "labor_force_participation_pct": "SL.TLF.CACT.ZS",
    "inflation_pct": "FP.CPI.TOTL.ZG",
    "gdp_per_capita_usd": "NY.GDP.PCAP.CD",
    "poverty_headcount_pct": "SI.POV.LMIC",
    "secondary_school_enrollment_pct": "SE.SEC.ENRR",
    "urban_population_pct": "SP.URB.TOTL.IN.ZS",
    "dependency_ratio_pct": "SP.POP.DPND",
}

COUNTRY_REGION_MAP = {
    "Afghanistan": "South Asia",
    "Bangladesh": "South Asia",
    "India": "South Asia",
    "Nepal": "South Asia",
    "Pakistan": "South Asia",
    "Sri Lanka": "South Asia",
    "Cambodia": "East Asia and Pacific",
    "Indonesia": "East Asia and Pacific",
    "Philippines": "East Asia and Pacific",
    "Vietnam": "East Asia and Pacific",
    "Egypt, Arab Rep.": "Middle East and North Africa",
    "Egypt": "Middle East and North Africa",
    "Morocco": "Middle East and North Africa",
    "Ethiopia": "Sub-Saharan Africa",
    "Ghana": "Sub-Saharan Africa",
    "Kenya": "Sub-Saharan Africa",
    "Malawi": "Sub-Saharan Africa",
    "Mozambique": "Sub-Saharan Africa",
    "Nigeria": "Sub-Saharan Africa",
    "Rwanda": "Sub-Saharan Africa",
    "Senegal": "Sub-Saharan Africa",
    "South Africa": "Sub-Saharan Africa",
    "Tanzania": "Sub-Saharan Africa",
    "Uganda": "Sub-Saharan Africa",
    "Zambia": "Sub-Saharan Africa",
}


@dataclass(frozen=True)
class LoadResult:
    """Container for cleaned data plus diagnostics used downstream."""

    raw_data: pd.DataFrame
    data: pd.DataFrame
    missingness_report: pd.DataFrame
    source_used: str


class WDIDataError(RuntimeError):
    """Raised when an explicit World Bank WDI request cannot be completed."""


def load_tri_data(source: str = "sample", save: bool = True) -> LoadResult:
    """Load and clean TRI input data.

    Parameters
    ----------
    source:
        "sample" uses the included reproducible prototype data.
        "wdi" requires a successful live World Bank WDI fetch and fails closed.
        "auto" tries WDI first and explicitly labels any sample-data fallback.
    save:
        When True, writes the processed dataset and missingness report.
    """

    source = source.lower().strip()
    if source not in {"sample", "wdi", "auto"}:
        raise ValueError("source must be one of: sample, wdi, auto")

    if source == "wdi":
        try:
            raw = fetch_wdi_data()
            source_used = "world_bank_wdi"
        except Exception as exc:  # noqa: BLE001 - preserve the original failure as context
            raise WDIDataError(
                "Explicit WDI mode failed. No sample-data fallback was used."
            ) from exc
    elif source == "auto":
        try:
            raw = fetch_wdi_data()
            source_used = "world_bank_wdi"
        except Exception as exc:  # noqa: BLE001 - auto mode explicitly permits fallback
            print(f"WDI fetch failed; auto mode is using labeled sample data. Reason: {exc}")
            raw = pd.read_csv(SAMPLE_DATA_PATH)
            source_used = "sample_fallback_after_wdi_failure"
    else:
        raw = pd.read_csv(SAMPLE_DATA_PATH)
        source_used = "sample"

    standardized = standardize_columns(raw)
    validate_schema(standardized)
    clean, missingness_report = clean_and_impute(standardized)

    if save:
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(PROCESSED_DATA_PATH, index=False)
        missingness_report.to_csv(MISSINGNESS_REPORT_PATH, index=False)

    return LoadResult(
        raw_data=standardized,
        data=clean,
        missingness_report=missingness_report,
        source_used=source_used,
    )


def fetch_wdi_data(year_start: int = 2021, year_end: int = 2024) -> pd.DataFrame:
    """Fetch a latest-available macro dataset from the World Bank WDI API.

    The live fetch is optional so the project can run offline in sample mode.
    Indicators that are not consistently available in WDI,
    such as informal employment and social protection spending, are kept as
    nullable columns and imputed transparently downstream.
    """

    import requests

    country_path = ";".join(WDI_COUNTRIES)
    frames: list[pd.DataFrame] = []
    for field_name, indicator_code in WDI_INDICATORS.items():
        url = (
            "https://api.worldbank.org/v2/country/"
            f"{country_path}/indicator/{indicator_code}"
        )
        params = {
            "format": "json",
            "per_page": 20000,
            "date": f"{year_start}:{year_end}",
        }
        response = requests.get(url, params=params, timeout=12)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Unexpected WDI response for {indicator_code}")

        rows = [
            {
                "country": item["country"]["value"],
                "year": int(item["date"]),
                field_name: item["value"],
            }
            for item in payload[1]
            if item.get("value") is not None
        ]
        indicator_df = pd.DataFrame(rows)
        if indicator_df.empty:
            continue
        latest = (
            indicator_df.sort_values(["country", "year"])
            .groupby("country", as_index=False)
            .tail(1)
            .rename(columns={"year": f"{field_name}_year"})
        )
        frames.append(latest[["country", f"{field_name}_year", field_name]])

    if not frames:
        raise ValueError("No WDI indicator data returned.")

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="country", how="outer")

    year_columns = [column for column in merged.columns if column.endswith("_year")]
    merged["year"] = merged[year_columns].max(axis=1)
    merged = merged.drop(columns=year_columns)
    merged["region"] = merged["country"].map(COUNTRY_REGION_MAP).fillna("Selected developing economy")
    merged["data_source_note"] = "World Bank WDI latest available values, with selected proxy gaps imputed"
    merged["social_protection_spend_pct_gdp"] = np.nan
    merged["informal_employment_pct"] = np.nan
    return merged[REQUIRED_COLUMNS]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, country names, and indicator naming conventions."""

    standardized = df.copy()
    standardized.columns = (
        standardized.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    rename_map = {
        "neet": "neet_rate_15_24_pct",
        "youth_unemployment": "youth_unemployment_pct",
        "labor_force_participation": "labor_force_participation_pct",
        "gdp_per_capita": "gdp_per_capita_usd",
        "poverty": "poverty_headcount_pct",
        "secondary_enrollment": "secondary_school_enrollment_pct",
        "dependency_ratio": "dependency_ratio_pct",
    }
    standardized = standardized.rename(columns=rename_map)

    standardized["country"] = standardized["country"].astype(str).str.strip()
    standardized["country"] = standardized["country"].replace({"Egypt, Arab Rep.": "Egypt"})
    standardized["region"] = standardized["region"].astype(str).str.strip()
    standardized["data_source_note"] = standardized["data_source_note"].fillna("Not specified")

    for column in NUMERIC_COLUMNS:
        if column in standardized.columns:
            standardized[column] = pd.to_numeric(standardized[column], errors="coerce")

    return standardized


def validate_schema(df: pd.DataFrame) -> None:
    """Raise a helpful error when expected modeling fields are unavailable."""

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")

    if df["country"].duplicated().any():
        duplicates = df.loc[df["country"].duplicated(), "country"].tolist()
        raise ValueError(f"Country names must be unique. Duplicates found: {duplicates}")

    if len(df) < 8:
        raise ValueError("TRI needs at least eight observations for a useful prototype index.")


def clean_and_impute(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean input data and impute missing numeric values with transparent rules."""

    clean = df[REQUIRED_COLUMNS].copy()
    missing_before = clean.isna()

    for column in NUMERIC_COLUMNS:
        if column not in clean.columns:
            continue
        if column == "year":
            clean[column] = clean[column].fillna(clean[column].median()).round().astype(int)
            continue

        region_medians = clean.groupby("region")[column].transform("median")
        global_median = clean[column].median()
        if pd.isna(global_median):
            global_median = 0.0
        clean[column] = clean[column].fillna(region_medians).fillna(global_median)

    imputed_fields = []
    numeric_model_columns = [column for column in NUMERIC_COLUMNS if column != "year"]
    for _, row in missing_before[numeric_model_columns].iterrows():
        fields = [column for column, was_missing in row.items() if was_missing]
        imputed_fields.append("; ".join(fields) if fields else "none")

    clean["missing_indicator_count"] = missing_before[numeric_model_columns].sum(axis=1).astype(int)
    clean["imputed_fields"] = imputed_fields
    clean["data_quality_flag"] = np.where(
        clean["missing_indicator_count"] == 0,
        "complete",
        "imputed",
    )

    clean = clean.sort_values("country").reset_index(drop=True)
    missingness_report = build_missingness_report(df)
    return clean, missingness_report


def build_missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missingness before imputation."""

    report = (
        df[REQUIRED_COLUMNS]
        .isna()
        .sum()
        .rename("missing_count")
        .reset_index()
        .rename(columns={"index": "field"})
    )
    report["missing_pct"] = (report["missing_count"] / len(df) * 100).round(2)
    report["handling_rule"] = report["field"].apply(_missingness_rule)
    return report


def _missingness_rule(field: str) -> str:
    if field in {"country", "region", "data_source_note"}:
        return "Required descriptive field; review manually if missing."
    if field == "year":
        return "Filled with median available year."
    return "Numeric field filled with region median, then global median if region median unavailable."


def build_data_dictionary(extra_fields: Iterable[str] | None = None) -> pd.DataFrame:
    """Return a clear data dictionary for workbook export."""

    descriptions = {
        "country": "Country or region observation.",
        "region": "Analytical region grouping.",
        "year": "Reference year or latest available year.",
        "data_source_note": "Source description for the observation.",
        "neet_rate_15_24_pct": "Youth not in employment, education, or training, percent of ages 15-24.",
        "youth_unemployment_pct": "Youth unemployment rate.",
        "labor_force_participation_pct": "Labor force participation rate; lower values imply weaker attachment.",
        "inflation_pct": "Consumer inflation rate used as cost-of-living pressure.",
        "gdp_per_capita_usd": "GDP per capita in current US dollars.",
        "poverty_headcount_pct": "Poverty headcount or poverty exposure proxy.",
        "secondary_school_enrollment_pct": "Secondary school enrollment; lower values imply an education gap.",
        "urban_population_pct": "Urban population share, included for context.",
        "dependency_ratio_pct": "Age dependency ratio.",
        "social_protection_spend_pct_gdp": "Social protection spend proxy where available.",
        "informal_employment_pct": "Informal employment proxy where available.",
        "missing_indicator_count": "Number of numeric fields imputed for the observation.",
        "imputed_fields": "Semicolon-delimited list of imputed fields.",
        "data_quality_flag": "Complete or imputed observation flag.",
        "neet_risk": "Normalized 0-1 NEET risk component.",
        "youth_unemployment_risk": "Normalized 0-1 youth unemployment risk component.",
        "poverty_risk": "Normalized 0-1 poverty risk component.",
        "education_gap_risk": "Reverse-coded normalized 0-1 education gap component.",
        "labor_market_risk": "Reverse-coded normalized 0-1 labor-market weakness component.",
        "inflation_risk": "Normalized 0-1 inflation pressure component.",
        "dependency_risk": "Normalized 0-1 dependency pressure component.",
        "income_weakness_risk": "Reverse-coded normalized 0-1 income weakness component.",
        "tri_score": "Weighted sum of the eight risk components, scaled from 0 to 100.",
        "tri_equal_weight_score": "Equal-weight benchmark score scaled from 0 to 100.",
        "risk_band": "Low, moderate, or high band assigned from the TRI score.",
        "top_risk_driver": "Largest weighted component contribution to TRI.",
        "second_risk_driver": "Second-largest weighted component contribution to TRI.",
        "recommended_policy_action": "Transparent rule-based action mapped from the risk band.",
        "classification_stability_pct": "Share of weight simulations retaining the baseline risk band.",
        "scenario_tri_score": "TRI score after applying a named aid-exit scenario equation.",
        "benefit_cost_ratio_proxy": "Directional avoided-benefit proxy divided by program-cost proxy.",
    }
    for risk_feature in [
        "neet_risk",
        "youth_unemployment_risk",
        "poverty_risk",
        "education_gap_risk",
        "labor_market_risk",
        "inflation_risk",
        "dependency_risk",
        "income_weakness_risk",
    ]:
        descriptions[f"{risk_feature}_weighted_contribution"] = (
            f"{risk_feature} multiplied by its TRI model weight."
        )
    if extra_fields:
        for field in extra_fields:
            descriptions.setdefault(field, "Derived TRI modeling field.")

    return pd.DataFrame(
        [{"field": field, "description": description} for field, description in descriptions.items()]
    )
