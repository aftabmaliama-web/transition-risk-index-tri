"""Feature engineering for the Transition Risk Index."""

from __future__ import annotations

import numpy as np
import pandas as pd


RISK_FEATURES = [
    "neet_risk",
    "youth_unemployment_risk",
    "poverty_risk",
    "education_gap_risk",
    "labor_market_risk",
    "inflation_risk",
    "dependency_risk",
    "income_weakness_risk",
]

FEATURE_SPECS = {
    "neet_risk": {
        "source": "neet_rate_15_24_pct",
        "higher_raw_is_risk": True,
        "description": "High youth NEET rates imply transition fragility.",
    },
    "youth_unemployment_risk": {
        "source": "youth_unemployment_pct",
        "higher_raw_is_risk": True,
        "description": "High youth unemployment implies weaker labor absorption.",
    },
    "poverty_risk": {
        "source": "poverty_headcount_pct",
        "higher_raw_is_risk": True,
        "description": "High poverty exposure increases risk during aid withdrawal.",
    },
    "education_gap_risk": {
        "source": "secondary_school_enrollment_pct",
        "higher_raw_is_risk": False,
        "description": "Lower secondary enrollment is reverse-coded as an education gap.",
    },
    "labor_market_risk": {
        "source": "labor_force_participation_pct",
        "higher_raw_is_risk": False,
        "description": "Lower labor force participation is reverse-coded as labor-market weakness.",
    },
    "inflation_risk": {
        "source": "inflation_pct",
        "higher_raw_is_risk": True,
        "description": "Higher inflation is treated as cost-of-living pressure.",
    },
    "dependency_risk": {
        "source": "dependency_ratio_pct",
        "higher_raw_is_risk": True,
        "description": "Higher dependency ratios imply more household pressure.",
    },
    "income_weakness_risk": {
        "source": "gdp_per_capita_usd",
        "higher_raw_is_risk": False,
        "description": "Lower GDP per capita is reverse-coded as income weakness.",
    },
}


def engineer_tri_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create normalized 0-1 risk features used by the TRI model.

    The prototype uses percentile-clipped min-max scaling. This keeps the method
    transparent for technical review while reducing the ability of one extreme
    value to dominate the index.
    """

    features = df.copy()
    metadata_rows: list[dict[str, object]] = []

    for risk_feature, spec in FEATURE_SPECS.items():
        source = spec["source"]
        higher_raw_is_risk = bool(spec["higher_raw_is_risk"])
        scaled, lower_bound, upper_bound = percentile_min_max_risk(
            features[source],
            higher_raw_is_risk=higher_raw_is_risk,
        )
        features[risk_feature] = scaled.round(4)
        metadata_rows.append(
            {
                "risk_feature": risk_feature,
                "source_indicator": source,
                "higher_raw_is_risk": higher_raw_is_risk,
                "scaling_method": "5th-95th percentile-clipped min-max",
                "lower_bound_used": round(float(lower_bound), 4),
                "upper_bound_used": round(float(upper_bound), 4),
                "description": spec["description"],
            }
        )

    features["average_component_risk"] = features[RISK_FEATURES].mean(axis=1).round(4)
    metadata = pd.DataFrame(metadata_rows)
    return features, metadata


def percentile_min_max_risk(
    values: pd.Series,
    higher_raw_is_risk: bool,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
) -> tuple[pd.Series, float, float]:
    """Scale a raw indicator to a 0-1 risk score using transparent bounds."""

    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    lower_bound = numeric.quantile(lower_quantile)
    upper_bound = numeric.quantile(upper_quantile)

    if np.isclose(lower_bound, upper_bound):
        scaled = pd.Series(0.5, index=values.index)
        return scaled, float(lower_bound), float(upper_bound)

    clipped = numeric.clip(lower=lower_bound, upper=upper_bound)
    scaled = (clipped - lower_bound) / (upper_bound - lower_bound)
    if not higher_raw_is_risk:
        scaled = 1 - scaled

    return scaled.clip(0, 1), float(lower_bound), float(upper_bound)
