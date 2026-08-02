"""Run the full Transition Risk Index pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

from src.charts import generate_all_charts
from src.data_loader import build_data_dictionary, load_tri_data
from src.export_excel import export_tri_workbook
from src.feature_engineering import RISK_FEATURES, engineer_tri_features
from src.scenarios import run_scenario_analysis
from src.scoring import score_tri
from src.sensitivity import run_sensitivity_analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Transition Risk Index pipeline.")
    parser.add_argument(
        "--source",
        choices=["sample", "wdi", "auto"],
        default="sample",
        help=(
            "Data source. sample is reproducible; wdi fails if the World Bank fetch fails; "
            "auto permits a sample fallback and records that source in the output."
        ),
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=1000,
        help="Number of random weight perturbation simulations for sensitivity analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_dir = PROJECT_ROOT / "data" / "processed"
    outputs_dir = PROJECT_ROOT / "outputs"
    charts_dir = outputs_dir / "charts"
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    load_result = load_tri_data(source=args.source, save=True)
    features_df, feature_metadata_df = engineer_tri_features(load_result.data)
    scored_df = score_tri(features_df)
    sensitivity_df, oat_sensitivity_df = run_sensitivity_analysis(
        feature_df=features_df,
        scored_df=scored_df,
        simulations=args.simulations,
    )
    scenario_df, scenario_assumptions_df = run_scenario_analysis(scored_df)

    features_df.to_csv(data_dir / "tri_feature_dataset.csv", index=False)
    feature_metadata_df.to_csv(data_dir / "tri_feature_metadata.csv", index=False)
    scored_df.to_csv(outputs_dir / "tri_rankings.csv", index=False)
    sensitivity_df.to_csv(outputs_dir / "tri_sensitivity_results.csv", index=False)
    oat_sensitivity_df.to_csv(outputs_dir / "tri_one_at_a_time_sensitivity.csv", index=False)
    scenario_df.to_csv(outputs_dir / "tri_scenario_results.csv", index=False)
    scenario_assumptions_df.to_csv(outputs_dir / "tri_scenario_assumptions.csv", index=False)

    chart_paths = generate_all_charts(
        scored_df=scored_df,
        sensitivity_df=sensitivity_df,
        scenario_df=scenario_df,
        output_dir=charts_dir,
    )

    extra_dictionary_fields = [
        *RISK_FEATURES,
        *[f"{feature}_weighted_contribution" for feature in RISK_FEATURES],
        "tri_score",
        "tri_equal_weight_score",
        "risk_band",
        "top_risk_driver",
        "second_risk_driver",
        "recommended_policy_action",
        "classification_stability_pct",
        "scenario_tri_score",
        "benefit_cost_ratio_proxy",
    ]
    data_dictionary_df = build_data_dictionary(extra_fields=extra_dictionary_fields)
    data_dictionary_df.to_csv(data_dir / "tri_data_dictionary.csv", index=False)

    workbook_path = export_tri_workbook(
        raw_df=load_result.raw_data,
        processed_features_df=features_df,
        scored_df=scored_df,
        sensitivity_df=sensitivity_df,
        scenario_df=scenario_df,
        feature_metadata_df=feature_metadata_df,
        scenario_assumptions_df=scenario_assumptions_df,
        missingness_report_df=load_result.missingness_report,
        data_dictionary_df=data_dictionary_df,
        output_path=outputs_dir / "TRI_dashboard.xlsx",
        source_used=load_result.source_used,
    )

    print("TRI pipeline completed.")
    print(f"Data source used: {load_result.source_used}")
    print(f"Workbook: {workbook_path}")
    print(f"Rankings: {outputs_dir / 'tri_rankings.csv'}")
    print(f"Sensitivity: {outputs_dir / 'tri_sensitivity_results.csv'}")
    print(f"Scenarios: {outputs_dir / 'tri_scenario_results.csv'}")
    print("Charts:")
    for chart_path in chart_paths:
        print(f" - {chart_path}")


if __name__ == "__main__":
    main()
