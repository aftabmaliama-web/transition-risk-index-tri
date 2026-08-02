"""Scenario simulation for aid-exit decisions using transparent assumptions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .scoring import assign_risk_band


SCENARIOS = [
    "Rapid withdrawal",
    "Gradual taper",
    "Targeted extension",
]

SCENARIO_PARAMETERS = {
    "monthly_aid_cost_per_person": 75.0,
    "administrative_cost_rate": 0.12,
    "avoided_regression_benefit_per_risk_point": 120.0,
    "beneficiary_base": 10000.0,
    "beneficiary_poverty_multiplier": 0.75,
    "rapid_months": 3.0,
    "rapid_base_shock": 3.0,
    "rapid_neet_coefficient": 9.0,
    "rapid_poverty_coefficient": 8.0,
    "rapid_inflation_coefficient": 4.0,
    "gradual_months": 8.0,
    "gradual_labor_support_cost": 80.0,
    "gradual_base_shock": 1.0,
    "gradual_neet_coefficient": 2.5,
    "gradual_poverty_coefficient": 2.0,
    "gradual_inflation_coefficient": 1.0,
    "gradual_education_offset": 2.0,
    "targeted_months": 12.0,
    "targeted_high_base_reduction": 7.0,
    "targeted_high_poverty_coefficient": 8.0,
    "targeted_high_neet_coefficient": 6.0,
    "targeted_high_youth_unemployment_coefficient": 4.0,
    "targeted_moderate_base_reduction": 4.0,
    "targeted_moderate_poverty_coefficient": 3.0,
    "targeted_moderate_neet_coefficient": 2.0,
    "targeted_low_reduction": 2.0,
    "targeted_high_labor_support_cost": 225.0,
    "targeted_moderate_labor_support_cost": 140.0,
    "targeted_low_labor_support_cost": 60.0,
}

SCENARIO_PARAMETER_NOTES = {
    "monthly_aid_cost_per_person": "Prototype monthly aid cost used for comparable scenario math.",
    "administrative_cost_rate": "Applied to direct aid and labor-support costs.",
    "avoided_regression_benefit_per_risk_point": "Proxy benefit per TRI point avoided versus rapid withdrawal.",
    "beneficiary_base": "Scale proxy only; it is not an observed beneficiary count.",
    "beneficiary_poverty_multiplier": "Raises the scale proxy with normalized poverty risk.",
    "rapid_months": "Months of support in the rapid-withdrawal scenario.",
    "gradual_months": "Months of support in the gradual-taper scenario.",
    "targeted_months": "Months of support in the targeted-extension scenario.",
}


def run_scenario_analysis(scored_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate three aid-exit scenarios and simple cost-benefit proxies."""

    rows: list[dict[str, object]] = []
    for _, row in scored_df.iterrows():
        rapid_score = _rapid_withdrawal_score(row)
        beneficiary_proxy = _beneficiary_proxy(row)
        for scenario in SCENARIOS:
            if scenario == "Rapid withdrawal":
                scenario_score = rapid_score
                months_of_support = int(SCENARIO_PARAMETERS["rapid_months"])
                labor_support_cost = 0.0
                assumption_note = "3-month withdrawal shock; higher NEET, poverty, and inflation increase risk."
            elif scenario == "Gradual taper":
                scenario_score = _gradual_taper_score(row)
                months_of_support = int(SCENARIO_PARAMETERS["gradual_months"])
                labor_support_cost = SCENARIO_PARAMETERS["gradual_labor_support_cost"]
                assumption_note = "6-9 month taper plus light employment or education support reduces shock versus rapid withdrawal."
            else:
                scenario_score = _targeted_extension_score(row)
                months_of_support = int(SCENARIO_PARAMETERS["targeted_months"])
                labor_support_cost = _targeted_support_cost(row)
                assumption_note = "High-risk observations receive extended aid plus stronger labor-market support."

            program_cost = _program_cost_proxy(
                beneficiary_proxy=beneficiary_proxy,
                months_of_support=months_of_support,
                labor_support_cost_per_person=labor_support_cost,
            )
            avoided_benefit = _avoided_benefit_proxy(
                beneficiary_proxy=beneficiary_proxy,
                rapid_reference_score=rapid_score,
                scenario_score=scenario_score,
            )
            net_benefit = avoided_benefit - program_cost
            benefit_cost_ratio = avoided_benefit / program_cost if program_cost else 0.0

            rows.append(
                {
                    "country": row["country"],
                    "region": row["region"],
                    "baseline_tri_score": round(float(row["tri_score"]), 2),
                    "baseline_risk_band": row["risk_band"],
                    "scenario": scenario,
                    "scenario_tri_score": round(float(scenario_score), 2),
                    "score_change_from_baseline": round(float(scenario_score - row["tri_score"]), 2),
                    "scenario_risk_band": assign_risk_band(scenario_score),
                    "beneficiary_proxy": int(round(beneficiary_proxy)),
                    "neet_risk": float(row["neet_risk"]),
                    "poverty_risk": float(row["poverty_risk"]),
                    "inflation_risk": float(row["inflation_risk"]),
                    "education_gap_risk": float(row["education_gap_risk"]),
                    "youth_unemployment_risk": float(row["youth_unemployment_risk"]),
                    "assumed_aid_cost_per_person": SCENARIO_PARAMETERS[
                        "monthly_aid_cost_per_person"
                    ],
                    "months_of_support": months_of_support,
                    "administrative_cost_rate": SCENARIO_PARAMETERS[
                        "administrative_cost_rate"
                    ],
                    "labor_support_cost_per_person": labor_support_cost,
                    "program_cost_proxy": round(float(program_cost), 2),
                    "avoided_regression_benefit_proxy": round(float(avoided_benefit), 2),
                    "estimated_net_benefit_proxy": round(float(net_benefit), 2),
                    "benefit_cost_ratio_proxy": round(float(benefit_cost_ratio), 2),
                    "assumptions_notes": assumption_note,
                }
            )

    scenario_df = pd.DataFrame(rows)
    assumptions = build_scenario_assumptions()
    return scenario_df, assumptions


def _rapid_withdrawal_score(row: pd.Series) -> float:
    shock = (
        SCENARIO_PARAMETERS["rapid_base_shock"]
        + SCENARIO_PARAMETERS["rapid_neet_coefficient"] * float(row["neet_risk"])
        + SCENARIO_PARAMETERS["rapid_poverty_coefficient"] * float(row["poverty_risk"])
        + SCENARIO_PARAMETERS["rapid_inflation_coefficient"] * float(row["inflation_risk"])
    )
    return float(np.clip(row["tri_score"] + shock, 0, 100))


def _gradual_taper_score(row: pd.Series) -> float:
    residual_shock = (
        SCENARIO_PARAMETERS["gradual_base_shock"]
        + SCENARIO_PARAMETERS["gradual_neet_coefficient"] * float(row["neet_risk"])
        + SCENARIO_PARAMETERS["gradual_poverty_coefficient"] * float(row["poverty_risk"])
        + SCENARIO_PARAMETERS["gradual_inflation_coefficient"] * float(row["inflation_risk"])
    )
    support_offset = SCENARIO_PARAMETERS["gradual_education_offset"] * (
        1 - float(row["education_gap_risk"])
    )
    return float(np.clip(row["tri_score"] + residual_shock - support_offset, 0, 100))


def _targeted_extension_score(row: pd.Series) -> float:
    if row["risk_band"] == "High transition risk":
        reduction = (
            SCENARIO_PARAMETERS["targeted_high_base_reduction"]
            + SCENARIO_PARAMETERS["targeted_high_poverty_coefficient"]
            * float(row["poverty_risk"])
            + SCENARIO_PARAMETERS["targeted_high_neet_coefficient"]
            * float(row["neet_risk"])
            + SCENARIO_PARAMETERS["targeted_high_youth_unemployment_coefficient"]
            * float(row["youth_unemployment_risk"])
        )
    elif row["risk_band"] == "Moderate transition risk":
        reduction = (
            SCENARIO_PARAMETERS["targeted_moderate_base_reduction"]
            + SCENARIO_PARAMETERS["targeted_moderate_poverty_coefficient"]
            * float(row["poverty_risk"])
            + SCENARIO_PARAMETERS["targeted_moderate_neet_coefficient"]
            * float(row["neet_risk"])
        )
    else:
        reduction = SCENARIO_PARAMETERS["targeted_low_reduction"]
    return float(np.clip(row["tri_score"] - reduction, 0, 100))


def _beneficiary_proxy(row: pd.Series) -> float:
    """Create a transparent scale proxy without using population counts."""

    base = SCENARIO_PARAMETERS["beneficiary_base"]
    risk_multiplier = 1 + float(row["tri_score"]) / 100
    poverty_multiplier = 1 + float(row["poverty_risk"]) * SCENARIO_PARAMETERS[
        "beneficiary_poverty_multiplier"
    ]
    return base * risk_multiplier * poverty_multiplier


def _targeted_support_cost(row: pd.Series) -> float:
    if row["risk_band"] == "High transition risk":
        return SCENARIO_PARAMETERS["targeted_high_labor_support_cost"]
    if row["risk_band"] == "Moderate transition risk":
        return SCENARIO_PARAMETERS["targeted_moderate_labor_support_cost"]
    return SCENARIO_PARAMETERS["targeted_low_labor_support_cost"]


def _program_cost_proxy(
    beneficiary_proxy: float,
    months_of_support: int,
    labor_support_cost_per_person: float,
) -> float:
    direct_cost = beneficiary_proxy * (
        SCENARIO_PARAMETERS["monthly_aid_cost_per_person"] * months_of_support
        + labor_support_cost_per_person
    )
    return direct_cost * (1 + SCENARIO_PARAMETERS["administrative_cost_rate"])


def _avoided_benefit_proxy(
    beneficiary_proxy: float,
    rapid_reference_score: float,
    scenario_score: float,
) -> float:
    avoided_points = max(0.0, rapid_reference_score - scenario_score)
    return (
        beneficiary_proxy
        * avoided_points
        * SCENARIO_PARAMETERS["avoided_regression_benefit_per_risk_point"]
    )


def build_scenario_assumptions() -> pd.DataFrame:
    """Return model assumptions for workbook and documentation export."""

    return pd.DataFrame(
        [
            {
                "assumption": name,
                "value": value,
                "notes": SCENARIO_PARAMETER_NOTES.get(
                    name,
                    "Explicit prototype coefficient used in the transparent scenario equations.",
                ),
            }
            for name, value in SCENARIO_PARAMETERS.items()
        ]
    )
