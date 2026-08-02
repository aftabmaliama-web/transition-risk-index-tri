"""Sensitivity analysis for TRI weight assumptions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .feature_engineering import RISK_FEATURES
from .scoring import TRI_WEIGHTS, assign_risk_band


def run_sensitivity_analysis(
    feature_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    simulations: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run random and one-at-a-time weight sensitivity analyses."""

    if simulations < 100:
        raise ValueError("Use at least 100 simulations for a meaningful sensitivity check.")

    random_results = random_weight_perturbation(
        feature_df=feature_df,
        scored_df=scored_df,
        simulations=simulations,
        seed=seed,
    )
    oat_results = one_at_a_time_weight_sensitivity(feature_df=feature_df, scored_df=scored_df)

    oat_summary = (
        oat_results.groupby("country")
        .agg(
            oat_min_score=("tri_score", "min"),
            oat_max_score=("tri_score", "max"),
            oat_band_changed=("risk_band", lambda values: int(values.nunique() > 1)),
        )
        .reset_index()
    )
    sensitivity = random_results.merge(oat_summary, on="country", how="left")
    sensitivity["oat_score_range"] = (
        sensitivity["oat_max_score"] - sensitivity["oat_min_score"]
    ).round(2)
    sensitivity["classification_unstable_flag"] = np.where(
        sensitivity["classification_stability_pct"] < 80,
        "unstable",
        "stable",
    )

    ordered_columns = [
        "country",
        "baseline_tri_score",
        "mean_simulated_score",
        "std_simulated_score",
        "min_score",
        "max_score",
        "baseline_risk_band",
        "most_common_simulated_band",
        "classification_stability_pct",
        "classification_unstable_flag",
        "oat_score_range",
        "oat_band_changed",
    ]
    return sensitivity[ordered_columns], oat_results


def random_weight_perturbation(
    feature_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    simulations: int,
    seed: int,
    concentration: float = 80.0,
) -> pd.DataFrame:
    """Simulate nearby plausible weights using a Dirichlet distribution."""

    aligned_features, aligned_scores = _align_inputs(feature_df, scored_df)
    rng = np.random.default_rng(seed)

    baseline_weights = np.array([TRI_WEIGHTS[feature] for feature in RISK_FEATURES])
    alpha = baseline_weights * concentration
    simulated_weights = rng.dirichlet(alpha, size=simulations)

    component_matrix = aligned_features[RISK_FEATURES].to_numpy(dtype=float)
    simulated_scores = component_matrix @ simulated_weights.T * 100
    simulated_bands = np.vectorize(assign_risk_band)(simulated_scores)

    rows: list[dict[str, object]] = []
    for row_index, (_, country_row) in enumerate(aligned_scores.iterrows()):
        country_scores = simulated_scores[row_index]
        country_bands = pd.Series(simulated_bands[row_index])
        baseline_band = country_row["risk_band"]
        stability = (country_bands == baseline_band).mean() * 100
        rows.append(
            {
                "country": country_row["country"],
                "baseline_tri_score": round(float(country_row["tri_score"]), 2),
                "mean_simulated_score": round(float(country_scores.mean()), 2),
                "std_simulated_score": round(float(country_scores.std(ddof=1)), 2),
                "min_score": round(float(country_scores.min()), 2),
                "max_score": round(float(country_scores.max()), 2),
                "baseline_risk_band": baseline_band,
                "most_common_simulated_band": country_bands.value_counts().idxmax(),
                "classification_stability_pct": round(float(stability), 1),
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["classification_stability_pct", "std_simulated_score"],
        ascending=[True, False],
    )


def one_at_a_time_weight_sensitivity(
    feature_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    perturbation: float = 0.20,
) -> pd.DataFrame:
    """Increase and decrease each weight one at a time, then renormalize."""

    aligned_features, aligned_scores = _align_inputs(feature_df, scored_df)
    baseline_weights = pd.Series(TRI_WEIGHTS)
    component_matrix = aligned_features[RISK_FEATURES].to_numpy(dtype=float)

    rows: list[dict[str, object]] = []
    for feature in RISK_FEATURES:
        for direction, factor in [("down_20_pct", 1 - perturbation), ("up_20_pct", 1 + perturbation)]:
            adjusted_weights = baseline_weights.copy()
            adjusted_weights.loc[feature] = adjusted_weights.loc[feature] * factor
            adjusted_weights = adjusted_weights / adjusted_weights.sum()
            scores = component_matrix @ adjusted_weights.loc[RISK_FEATURES].to_numpy(dtype=float) * 100
            for row_index, (_, country_row) in enumerate(aligned_scores.iterrows()):
                tri_score = round(float(scores[row_index]), 2)
                rows.append(
                    {
                        "country": country_row["country"],
                        "tested_weight": feature,
                        "weight_direction": direction,
                        "tri_score": tri_score,
                        "risk_band": assign_risk_band(tri_score),
                        "baseline_tri_score": round(float(country_row["tri_score"]), 2),
                        "baseline_risk_band": country_row["risk_band"],
                    }
                )

    return pd.DataFrame(rows)


def _align_inputs(
    feature_df: pd.DataFrame,
    scored_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align feature and score frames by country for matrix calculations."""

    features = feature_df.set_index("country").copy()
    scores = scored_df.set_index("country").copy()
    shared = scores.index.intersection(features.index)
    if len(shared) == 0:
        raise ValueError("Feature and scored data have no countries in common.")

    return features.loc[shared].reset_index(), scores.loc[shared].reset_index()
