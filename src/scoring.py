"""TRI scoring methods and recommendation rules."""

from __future__ import annotations

import pandas as pd

from .feature_engineering import RISK_FEATURES


TRI_WEIGHTS = {
    "neet_risk": 0.25,
    "youth_unemployment_risk": 0.15,
    "poverty_risk": 0.15,
    "education_gap_risk": 0.10,
    "labor_market_risk": 0.10,
    "inflation_risk": 0.10,
    "dependency_risk": 0.10,
    "income_weakness_risk": 0.05,
}

DRIVER_LABELS = {
    "neet_risk": "NEET risk",
    "youth_unemployment_risk": "Youth unemployment risk",
    "poverty_risk": "Poverty exposure",
    "education_gap_risk": "Education gap",
    "labor_market_risk": "Labor-market weakness",
    "inflation_risk": "Inflation pressure",
    "dependency_risk": "Dependency pressure",
    "income_weakness_risk": "Income weakness",
}

POLICY_ACTIONS = {
    "Low transition risk": "Recommend tapering support over 3 months with light monitoring.",
    "Moderate transition risk": "Recommend tapering support over 6-9 months with employment or education support.",
    "High transition risk": "Recommend extending support for 12 months and pairing aid with labor-market intervention, training, or targeted case management.",
}


def score_tri(df: pd.DataFrame) -> pd.DataFrame:
    """Compute TRI scores, risk bands, and weighted risk drivers."""

    scored = df.copy()
    validate_risk_features(scored)

    contribution_columns = []
    for feature, weight in TRI_WEIGHTS.items():
        contribution_column = f"{feature}_weighted_contribution"
        scored[contribution_column] = (scored[feature] * weight).round(6)
        contribution_columns.append(contribution_column)

    scored["tri_score"] = (scored[contribution_columns].sum(axis=1) * 100).round(2)
    scored["tri_equal_weight_score"] = equal_weight_score(scored).round(2)
    scored["risk_band"] = scored["tri_score"].apply(assign_risk_band)

    driver_pairs = scored[RISK_FEATURES].apply(
        _top_two_weighted_drivers,
        axis=1,
        result_type="expand",
    )
    scored["top_risk_driver"] = driver_pairs[0]
    scored["second_risk_driver"] = driver_pairs[1]
    scored["recommended_policy_action"] = scored["risk_band"].map(POLICY_ACTIONS)

    front_columns = [
        "country",
        "region",
        "year",
        "tri_score",
        "tri_equal_weight_score",
        "risk_band",
        "top_risk_driver",
        "second_risk_driver",
        "recommended_policy_action",
    ]
    other_columns = [column for column in scored.columns if column not in front_columns]
    return scored[front_columns + other_columns].sort_values("tri_score", ascending=False)


def validate_risk_features(df: pd.DataFrame) -> None:
    missing = [feature for feature in RISK_FEATURES if feature not in df.columns]
    if missing:
        raise ValueError(f"Cannot score TRI. Missing risk features: {missing}")


def weighted_index_score(df: pd.DataFrame) -> pd.Series:
    """Apply the explicit TRI weight set and convert to a 0-100 score."""

    return sum(df[feature] * weight for feature, weight in TRI_WEIGHTS.items()) * 100


def equal_weight_score(df: pd.DataFrame) -> pd.Series:
    """Compute an equal-weight benchmark score."""

    return df[RISK_FEATURES].mean(axis=1) * 100


def assign_risk_band(score: float) -> str:
    """Map a 0-100 TRI score into the prototype risk bands."""

    if score <= 30:
        return "Low transition risk"
    if score <= 60:
        return "Moderate transition risk"
    return "High transition risk"


def _top_two_weighted_drivers(row: pd.Series) -> tuple[str, str]:
    """Return the two largest weighted contributions to the TRI score."""

    weighted_components = pd.Series(
        {feature: float(row[feature]) * weight for feature, weight in TRI_WEIGHTS.items()}
    )
    sorted_features = weighted_components.sort_values(ascending=False, kind="stable")
    return (
        DRIVER_LABELS[sorted_features.index[0]],
        DRIVER_LABELS[sorted_features.index[1]],
    )
