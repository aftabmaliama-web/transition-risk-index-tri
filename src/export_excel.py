"""Auditable Excel workbook export for the Transition Risk Index."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from xlsxwriter.utility import xl_col_to_name, xl_range

from .feature_engineering import FEATURE_SPECS, RISK_FEATURES
from .scoring import DRIVER_LABELS, POLICY_ACTIONS, TRI_WEIGHTS


RISK_BAND_COLORS = {
    "Low transition risk": "#DDEFD8",
    "Moderate transition risk": "#FFF0CC",
    "High transition risk": "#F6D6D2",
}


def export_tri_workbook(
    raw_df: pd.DataFrame,
    processed_features_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    feature_metadata_df: pd.DataFrame,
    scenario_assumptions_df: pd.DataFrame,
    missingness_report_df: pd.DataFrame,
    data_dictionary_df: pd.DataFrame,
    output_path: Path | str,
    source_used: str,
) -> Path:
    """Create a formula-driven TRI workbook with traceable assumptions and charts."""

    workbook_path = Path(output_path)
    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    assumptions_df = build_model_assumptions(
        feature_metadata_df=feature_metadata_df,
        scenario_assumptions_df=scenario_assumptions_df,
        missingness_report_df=missingness_report_df,
    )
    assumption_rows = _assumption_row_lookup(assumptions_df)

    with pd.ExcelWriter(workbook_path, engine="xlsxwriter") as writer:
        workbook = writer.book
        workbook.set_properties(
            {
                "title": "Transition Risk Index decision model",
                "subject": "Aid-exit transition risk scoring and scenario analysis",
                "author": "Aftab Mali",
                "comments": "Assumption-driven prototype; not a validated predictive model.",
            }
        )
        formats = _build_formats(workbook)

        _write_readme_tab(writer, source_used=source_used, formats=formats)
        _write_table_sheet(writer, "Raw_Data", raw_df, formats)
        _write_processed_features_sheet(
            writer,
            processed_features_df,
            feature_metadata_df,
            assumption_rows,
            formats,
        )
        _write_model_output_sheet(writer, scored_df, assumption_rows, formats)
        _write_table_sheet(writer, "Sensitivity_Analysis", sensitivity_df, formats)
        _write_scenario_sheet(writer, scenario_df, assumption_rows, formats)
        _write_assumptions_sheet(writer, assumptions_df, formats)
        _write_table_sheet(writer, "Data_Dictionary", data_dictionary_df, formats)
        _write_dashboard_tab(writer, scored_df, sensitivity_df, scenario_df, formats)

    return workbook_path


def build_model_assumptions(
    feature_metadata_df: pd.DataFrame,
    scenario_assumptions_df: pd.DataFrame,
    missingness_report_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine model weights, scaling bounds, scenario parameters, and missingness."""

    weight_rows = [
        {
            "assumption_type": "TRI weight",
            "field": feature,
            "display_label": DRIVER_LABELS[feature],
            "value": weight,
            "lower_bound": "",
            "upper_bound": "",
            "notes": "Editable model weight; the eight weights must sum to 1.00.",
        }
        for feature, weight in TRI_WEIGHTS.items()
    ]
    scaling_rows = [
        {
            "assumption_type": "Feature scaling",
            "field": row["risk_feature"],
            "display_label": DRIVER_LABELS[row["risk_feature"]],
            "value": row["scaling_method"],
            "lower_bound": row["lower_bound_used"],
            "upper_bound": row["upper_bound_used"],
            "notes": (
                f"Source indicator: {row['source_indicator']}; "
                f"higher raw values imply risk: {row['higher_raw_is_risk']}."
            ),
        }
        for _, row in feature_metadata_df.iterrows()
    ]
    scenario_rows = [
        {
            "assumption_type": "Scenario parameter",
            "field": row["assumption"],
            "display_label": row["assumption"].replace("_", " ").title(),
            "value": row["value"],
            "lower_bound": "",
            "upper_bound": "",
            "notes": row["notes"],
        }
        for _, row in scenario_assumptions_df.iterrows()
    ]
    missingness_rows = [
        {
            "assumption_type": "Missing data",
            "field": row["field"],
            "display_label": row["field"].replace("_", " ").title(),
            "value": f"{row['missing_count']} missing ({row['missing_pct']}%)",
            "lower_bound": "",
            "upper_bound": "",
            "notes": row["handling_rule"],
        }
        for _, row in missingness_report_df.iterrows()
    ]
    return pd.DataFrame(weight_rows + scaling_rows + scenario_rows + missingness_rows)


def _write_readme_tab(writer: pd.ExcelWriter, source_used: str, formats: dict) -> None:
    worksheet = writer.book.add_worksheet("README")
    writer.sheets["README"] = worksheet
    worksheet.hide_gridlines(2)
    worksheet.set_column("A:A", 28)
    worksheet.set_column("B:B", 96)
    worksheet.set_row(0, 28)

    rows = [
        ("Workbook", "Transition Risk Index decision model"),
        ("Model version", "v1.0"),
        ("Data source used", source_used),
        (
            "Purpose",
            "Assumption-driven decision-support model for examining transition risk when aid or social support is tapered.",
        ),
        (
            "Important limitation",
            "TRI is an index and scenario framework, not a validated predictive model or a household-level eligibility tool.",
        ),
        (
            "Formula model",
            "Processed risk features, weighted contributions, TRI scores, risk bands, scenarios, dashboard metrics, and charts are formula-linked.",
        ),
        (
            "Editable inputs",
            "Review the blue input cells in Model_Assumptions. The eight TRI weights should always sum to 1.00.",
        ),
        (
            "Navigation",
            "Use Dashboard for summaries, TRI_Model_Output for score lineage, Scenario_Analysis for scenario equations, and Model_Assumptions for parameters.",
        ),
    ]
    worksheet.merge_range("A1:B1", "Transition Risk Index", formats["title"])
    for row_index, (label, value) in enumerate(rows, start=2):
        worksheet.write(row_index, 0, label, formats["label"])
        worksheet.write(row_index, 1, value, formats["wrapped"])
        worksheet.set_row(row_index, 34 if len(value) > 90 else 22)


def _write_table_sheet(
    writer: pd.ExcelWriter,
    sheet_name: str,
    df: pd.DataFrame,
    formats: dict,
) -> None:
    clean_df = _excel_safe_df(df)
    clean_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    worksheet = writer.sheets[sheet_name]
    _prepare_table_sheet(worksheet, clean_df, formats, table_name=sheet_name)


def _write_processed_features_sheet(
    writer: pd.ExcelWriter,
    df: pd.DataFrame,
    feature_metadata_df: pd.DataFrame,
    assumption_rows: dict[tuple[str, str], int],
    formats: dict,
) -> None:
    sheet_name = "Processed_Features"
    clean_df = _excel_safe_df(df)
    clean_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    worksheet = writer.sheets[sheet_name]
    _prepare_table_sheet(worksheet, clean_df, formats, table_name=sheet_name)

    metadata = feature_metadata_df.set_index("risk_feature")
    for row_offset, (_, row) in enumerate(df.iterrows(), start=1):
        excel_row = row_offset + 1
        for feature in RISK_FEATURES:
            feature_col = df.columns.get_loc(feature)
            source = FEATURE_SPECS[feature]["source"]
            source_col = df.columns.get_loc(source)
            source_cell = f"{xl_col_to_name(source_col)}{excel_row}"
            assumption_row = assumption_rows[("Feature scaling", feature)]
            lower_ref = f"'Model_Assumptions'!$E${assumption_row}"
            upper_ref = f"'Model_Assumptions'!$F${assumption_row}"
            scaled = (
                f"MAX(0,MIN(1,({source_cell}-{lower_ref})/({upper_ref}-{lower_ref})))"
            )
            if FEATURE_SPECS[feature]["higher_raw_is_risk"]:
                formula = f"=IF({upper_ref}={lower_ref},0.5,{scaled})"
            else:
                formula = f"=IF({upper_ref}={lower_ref},0.5,1-{scaled})"
            worksheet.write_formula(
                row_offset,
                feature_col,
                formula,
                formats["risk_component"],
                float(row[feature]),
            )

        first_feature_col = df.columns.get_loc(RISK_FEATURES[0])
        last_feature_col = df.columns.get_loc(RISK_FEATURES[-1])
        average_col = df.columns.get_loc("average_component_risk")
        formula = (
            f"=AVERAGE({xl_col_to_name(first_feature_col)}{excel_row}:"
            f"{xl_col_to_name(last_feature_col)}{excel_row})"
        )
        worksheet.write_formula(
            row_offset,
            average_col,
            formula,
            formats["risk_component"],
            float(row["average_component_risk"]),
        )


def _write_model_output_sheet(
    writer: pd.ExcelWriter,
    df: pd.DataFrame,
    assumption_rows: dict[tuple[str, str], int],
    formats: dict,
) -> None:
    sheet_name = "TRI_Model_Output"
    clean_df = _excel_safe_df(df)
    clean_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    worksheet = writer.sheets[sheet_name]
    _prepare_table_sheet(worksheet, clean_df, formats, table_name=sheet_name)

    contribution_columns = [f"{feature}_weighted_contribution" for feature in RISK_FEATURES]
    label_start = assumption_rows[("TRI weight", RISK_FEATURES[0])]
    label_end = assumption_rows[("TRI weight", RISK_FEATURES[-1])]
    label_range = f"'Model_Assumptions'!$C${label_start}:$C${label_end}"

    for row_offset, (_, row) in enumerate(df.iterrows(), start=1):
        excel_row = row_offset + 1
        for feature, contribution_column in zip(RISK_FEATURES, contribution_columns):
            risk_col = df.columns.get_loc(feature)
            contribution_col = df.columns.get_loc(contribution_column)
            weight_row = assumption_rows[("TRI weight", feature)]
            formula = (
                f"={xl_col_to_name(risk_col)}{excel_row}*"
                f"'Model_Assumptions'!$D${weight_row}"
            )
            worksheet.write_formula(
                row_offset,
                contribution_col,
                formula,
                formats["contribution"],
                float(row[contribution_column]),
            )

        first_contribution_col = df.columns.get_loc(contribution_columns[0])
        last_contribution_col = df.columns.get_loc(contribution_columns[-1])
        contribution_range = (
            f"{xl_col_to_name(first_contribution_col)}{excel_row}:"
            f"{xl_col_to_name(last_contribution_col)}{excel_row}"
        )
        tri_col = df.columns.get_loc("tri_score")
        equal_col = df.columns.get_loc("tri_equal_weight_score")
        first_risk_col = df.columns.get_loc(RISK_FEATURES[0])
        last_risk_col = df.columns.get_loc(RISK_FEATURES[-1])
        risk_range = (
            f"{xl_col_to_name(first_risk_col)}{excel_row}:"
            f"{xl_col_to_name(last_risk_col)}{excel_row}"
        )
        tri_cell = f"{xl_col_to_name(tri_col)}{excel_row}"

        worksheet.write_formula(
            row_offset,
            tri_col,
            f"=ROUND(SUM({contribution_range})*100,2)",
            formats["score"],
            float(row["tri_score"]),
        )
        worksheet.write_formula(
            row_offset,
            equal_col,
            f"=ROUND(AVERAGE({risk_range})*100,2)",
            formats["score"],
            float(row["tri_equal_weight_score"]),
        )

        risk_band_col = df.columns.get_loc("risk_band")
        worksheet.write_formula(
            row_offset,
            risk_band_col,
            f'=IF({tri_cell}<=30,"Low transition risk",IF({tri_cell}<=60,"Moderate transition risk","High transition risk"))',
            formats["body"],
            row["risk_band"],
        )
        top_driver_col = df.columns.get_loc("top_risk_driver")
        second_driver_col = df.columns.get_loc("second_risk_driver")
        worksheet.write_formula(
            row_offset,
            top_driver_col,
            f"=INDEX({label_range},MATCH(MAX({contribution_range}),{contribution_range},0))",
            formats["body"],
            row["top_risk_driver"],
        )
        worksheet.write_formula(
            row_offset,
            second_driver_col,
            f"=INDEX({label_range},MATCH(LARGE({contribution_range},2),{contribution_range},0))",
            formats["body"],
            row["second_risk_driver"],
        )
        action_col = df.columns.get_loc("recommended_policy_action")
        action_formula = (
            f'=IF({tri_cell}<=30,"{POLICY_ACTIONS["Low transition risk"]}",'
            f'IF({tri_cell}<=60,"{POLICY_ACTIONS["Moderate transition risk"]}",'
            f'"{POLICY_ACTIONS["High transition risk"]}"))'
        )
        worksheet.write_formula(
            row_offset,
            action_col,
            action_formula,
            formats["wrapped"],
            row["recommended_policy_action"],
        )


def _write_scenario_sheet(
    writer: pd.ExcelWriter,
    df: pd.DataFrame,
    assumption_rows: dict[tuple[str, str], int],
    formats: dict,
) -> None:
    sheet_name = "Scenario_Analysis"
    clean_df = _excel_safe_df(df)
    clean_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    worksheet = writer.sheets[sheet_name]
    _prepare_table_sheet(worksheet, clean_df, formats, table_name=sheet_name)

    output_columns = {
        column: xl_col_to_name(_model_output_column_index(column, df))
        for column in [
            "country",
            "tri_score",
            "risk_band",
            *RISK_FEATURES,
        ]
    }

    def parameter_ref(name: str) -> str:
        row_number = assumption_rows[("Scenario parameter", name)]
        return f"'Model_Assumptions'!$D${row_number}"

    output_country_range = "'TRI_Model_Output'!$A$2:$A$25"
    for row_offset, (_, row) in enumerate(df.iterrows(), start=1):
        excel_row = row_offset + 1
        country_cell = f"A{excel_row}"
        scenario_cell = f"E{excel_row}"
        baseline_cell = f"C{excel_row}"
        baseline_band_cell = f"D{excel_row}"

        def output_lookup(column: str) -> str:
            column_letter = output_columns[column]
            return (
                f"INDEX('TRI_Model_Output'!${column_letter}$2:${column_letter}$25,"
                f"MATCH({country_cell},{output_country_range},0))"
            )

        formula_values = {
            "baseline_tri_score": f"={output_lookup('tri_score')}",
            "baseline_risk_band": f"={output_lookup('risk_band')}",
            "neet_risk": f"={output_lookup('neet_risk')}",
            "poverty_risk": f"={output_lookup('poverty_risk')}",
            "inflation_risk": f"={output_lookup('inflation_risk')}",
            "education_gap_risk": f"={output_lookup('education_gap_risk')}",
            "youth_unemployment_risk": f"={output_lookup('youth_unemployment_risk')}",
            "assumed_aid_cost_per_person": f"={parameter_ref('monthly_aid_cost_per_person')}",
            "administrative_cost_rate": f"={parameter_ref('administrative_cost_rate')}",
        }
        for column, formula in formula_values.items():
            worksheet.write_formula(
                row_offset,
                df.columns.get_loc(column),
                formula,
                _scenario_format(column, formats),
                row[column],
            )

        neet = f"J{excel_row}"
        poverty = f"K{excel_row}"
        inflation = f"L{excel_row}"
        education = f"M{excel_row}"
        youth = f"N{excel_row}"
        rapid_score = (
            f"{baseline_cell}+{parameter_ref('rapid_base_shock')}+"
            f"{parameter_ref('rapid_neet_coefficient')}*{neet}+"
            f"{parameter_ref('rapid_poverty_coefficient')}*{poverty}+"
            f"{parameter_ref('rapid_inflation_coefficient')}*{inflation}"
        )
        gradual_score = (
            f"{baseline_cell}+{parameter_ref('gradual_base_shock')}+"
            f"{parameter_ref('gradual_neet_coefficient')}*{neet}+"
            f"{parameter_ref('gradual_poverty_coefficient')}*{poverty}+"
            f"{parameter_ref('gradual_inflation_coefficient')}*{inflation}-"
            f"{parameter_ref('gradual_education_offset')}*(1-{education})"
        )
        targeted_reduction = (
            f'IF({baseline_band_cell}="High transition risk",'
            f"{parameter_ref('targeted_high_base_reduction')}+"
            f"{parameter_ref('targeted_high_poverty_coefficient')}*{poverty}+"
            f"{parameter_ref('targeted_high_neet_coefficient')}*{neet}+"
            f"{parameter_ref('targeted_high_youth_unemployment_coefficient')}*{youth},"
            f'IF({baseline_band_cell}="Moderate transition risk",'
            f"{parameter_ref('targeted_moderate_base_reduction')}+"
            f"{parameter_ref('targeted_moderate_poverty_coefficient')}*{poverty}+"
            f"{parameter_ref('targeted_moderate_neet_coefficient')}*{neet},"
            f"{parameter_ref('targeted_low_reduction')}))"
        )
        scenario_score_formula = (
            f'=ROUND(MAX(0,MIN(100,IF({scenario_cell}="Rapid withdrawal",{rapid_score},'
            f'IF({scenario_cell}="Gradual taper",{gradual_score},'
            f"{baseline_cell}-{targeted_reduction})))),2)"
        )
        scenario_score_col = df.columns.get_loc("scenario_tri_score")
        worksheet.write_formula(
            row_offset,
            scenario_score_col,
            scenario_score_formula,
            formats["score"],
            float(row["scenario_tri_score"]),
        )
        scenario_score_cell = f"{xl_col_to_name(scenario_score_col)}{excel_row}"
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("score_change_from_baseline"),
            f"=ROUND({scenario_score_cell}-{baseline_cell},2)",
            formats["score"],
            float(row["score_change_from_baseline"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("scenario_risk_band"),
            f'=IF({scenario_score_cell}<=30,"Low transition risk",IF({scenario_score_cell}<=60,"Moderate transition risk","High transition risk"))',
            formats["body"],
            row["scenario_risk_band"],
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("beneficiary_proxy"),
            (
                f"=ROUND({parameter_ref('beneficiary_base')}*(1+{baseline_cell}/100)*"
                f"(1+{poverty}*{parameter_ref('beneficiary_poverty_multiplier')}),0)"
            ),
            formats["integer"],
            int(row["beneficiary_proxy"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("months_of_support"),
            (
                f'=IF({scenario_cell}="Rapid withdrawal",{parameter_ref("rapid_months")},'
                f'IF({scenario_cell}="Gradual taper",{parameter_ref("gradual_months")},'
                f'{parameter_ref("targeted_months")}))'
            ),
            formats["integer"],
            int(row["months_of_support"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("labor_support_cost_per_person"),
            (
                f'=IF({scenario_cell}="Rapid withdrawal",0,IF({scenario_cell}="Gradual taper",'
                f'{parameter_ref("gradual_labor_support_cost")},'
                f'IF({baseline_band_cell}="High transition risk",{parameter_ref("targeted_high_labor_support_cost")},'
                f'IF({baseline_band_cell}="Moderate transition risk",{parameter_ref("targeted_moderate_labor_support_cost")},'
                f'{parameter_ref("targeted_low_labor_support_cost")}))))'
            ),
            formats["currency"],
            float(row["labor_support_cost_per_person"]),
        )
        beneficiary_cell = f"I{excel_row}"
        aid_cell = f"O{excel_row}"
        months_cell = f"P{excel_row}"
        admin_cell = f"Q{excel_row}"
        labor_cell = f"R{excel_row}"
        program_cell = f"S{excel_row}"
        avoided_cell = f"T{excel_row}"
        program_formula = (
            f"=ROUND({beneficiary_cell}*({aid_cell}*{months_cell}+{labor_cell})*"
            f"(1+{admin_cell}),2)"
        )
        avoided_formula = (
            f"=ROUND({beneficiary_cell}*MAX(0,{rapid_score}-{scenario_score_cell})*"
            f"{parameter_ref('avoided_regression_benefit_per_risk_point')},2)"
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("program_cost_proxy"),
            program_formula,
            formats["currency"],
            float(row["program_cost_proxy"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("avoided_regression_benefit_proxy"),
            avoided_formula,
            formats["currency"],
            float(row["avoided_regression_benefit_proxy"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("estimated_net_benefit_proxy"),
            f"=ROUND({avoided_cell}-{program_cell},2)",
            formats["currency"],
            float(row["estimated_net_benefit_proxy"]),
        )
        worksheet.write_formula(
            row_offset,
            df.columns.get_loc("benefit_cost_ratio_proxy"),
            f"=IF({program_cell}=0,0,ROUND({avoided_cell}/{program_cell},2))",
            formats["ratio"],
            float(row["benefit_cost_ratio_proxy"]),
        )


def _write_assumptions_sheet(writer: pd.ExcelWriter, df: pd.DataFrame, formats: dict) -> None:
    sheet_name = "Model_Assumptions"
    clean_df = _excel_safe_df(df)
    clean_df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    worksheet = writer.sheets[sheet_name]
    _prepare_table_sheet(worksheet, clean_df, formats, table_name=sheet_name)
    for row_offset, (_, row) in enumerate(df.iterrows(), start=1):
        if row["assumption_type"] in {"TRI weight", "Scenario parameter"}:
            worksheet.write(row_offset, 3, row["value"], formats["input"])

    weight_start = 1
    weight_end = len(TRI_WEIGHTS)
    worksheet.set_column("I:I", 22)
    worksheet.set_column("J:J", 14)
    worksheet.write(1, 8, "Weight total", formats["label"])
    worksheet.write_formula(
        1,
        9,
        f"=SUM(D{weight_start + 1}:D{weight_end + 1})",
        formats["input_total"],
        sum(TRI_WEIGHTS.values()),
    )
    worksheet.conditional_format(
        1,
        9,
        1,
        9,
        {
            "type": "cell",
            "criteria": "not between",
            "minimum": 0.999999,
            "maximum": 1.000001,
            "format": formats["high"],
        },
    )


def _write_dashboard_tab(
    writer: pd.ExcelWriter,
    scored_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    formats: dict,
) -> None:
    workbook = writer.book
    worksheet = workbook.add_worksheet("Dashboard")
    writer.sheets["Dashboard"] = worksheet
    worksheet.hide_gridlines(2)
    worksheet.freeze_panes(8, 0)
    worksheet.set_column("A:A", 22)
    worksheet.set_column("B:B", 20)
    worksheet.set_column("C:C", 13)
    worksheet.set_column("D:D", 24)
    worksheet.set_column("E:E", 24)
    worksheet.set_column("F:F", 42)
    worksheet.set_column("G:G", 13)
    worksheet.set_column("H:H", 26)
    worksheet.set_column("I:W", 13)

    worksheet.merge_range("A1:W1", "Transition Risk Index Dashboard", formats["title"])
    worksheet.merge_range(
        "A2:W2",
        "Formula-linked summary of assumption-driven country scores and aid-exit scenarios",
        formats["subtitle"],
    )

    score_range = "'TRI_Model_Output'!$D$2:$D$25"
    band_range = "'TRI_Model_Output'!$F$2:$F$25"
    country_range = "'TRI_Model_Output'!$A$2:$A$25"
    driver_range = "'TRI_Model_Output'!$G$2:$G$25"
    average_score = float(scored_df["tri_score"].mean())
    counts = scored_df["risk_band"].value_counts()
    highest_country = scored_df.iloc[0]["country"]
    common_driver = scored_df["top_risk_driver"].mode().iloc[0]
    cards = [
        ("A4:B4", "A5:B6", "Average TRI score", f"=AVERAGE({score_range})", average_score, formats["card_number"]),
        ("D4:E4", "D5:E6", "Low-risk countries", f'=COUNTIF({band_range},"Low transition risk")', int(counts.get("Low transition risk", 0)), formats["card_number"]),
        ("G4:H4", "G5:H6", "Moderate-risk countries", f'=COUNTIF({band_range},"Moderate transition risk")', int(counts.get("Moderate transition risk", 0)), formats["card_number"]),
        ("J4:K4", "J5:K6", "High-risk countries", f'=COUNTIF({band_range},"High transition risk")', int(counts.get("High transition risk", 0)), formats["card_number"]),
        ("M4:O4", "M5:O6", "Highest-risk country", f"=INDEX({country_range},MATCH(MAX({score_range}),{score_range},0))", highest_country, formats["card_text"]),
        ("Q4:T4", "Q5:T6", "Most common weighted driver", "=INDEX($H$46:$H$53,MATCH(MAX($I$46:$I$53),$I$46:$I$53,0))", common_driver, formats["card_text"]),
    ]
    for label_range, value_range, label, formula, value, value_format in cards:
        worksheet.merge_range(label_range, label, formats["card_label"])
        worksheet.merge_range(value_range, "", value_format)
        top_left = value_range.split(":")[0]
        worksheet.write_formula(top_left, formula, value_format, value)

    ranking_columns = [
        "country",
        "region",
        "tri_score",
        "risk_band",
        "top_risk_driver",
        "recommended_policy_action",
    ]
    _write_dashboard_linked_table(
        worksheet,
        scored_df.head(12),
        ranking_columns,
        source_sheet="TRI_Model_Output",
        source_df=scored_df,
        start_row=8,
        start_col=0,
        title="Country Rankings",
        table_name="DashboardRankings",
        formats=formats,
    )

    top_chart = workbook.add_chart({"type": "bar"})
    top_chart.add_series(
        {
            "name": "TRI score",
            "categories": "=Dashboard!$A$11:$A$20",
            "values": "=Dashboard!$C$11:$C$20",
            "fill": {"color": "#C44536"},
            "border": {"none": True},
        }
    )
    top_chart.set_title({"name": "Top 10 transition risk scores"})
    top_chart.set_x_axis({"name": "TRI score (0-100)", "min": 0, "max": 100})
    top_chart.set_legend({"none": True})
    top_chart.set_style(10)
    worksheet.insert_chart("H9", top_chart, {"x_scale": 1.22, "y_scale": 1.18})

    band_summary = pd.DataFrame(
        {
            "risk_band": [
                "Low transition risk",
                "Moderate transition risk",
                "High transition risk",
            ],
            "country_count": [
                int(counts.get("Low transition risk", 0)),
                int(counts.get("Moderate transition risk", 0)),
                int(counts.get("High transition risk", 0)),
            ],
        }
    )
    _write_dashboard_formula_table(
        worksheet,
        band_summary,
        start_row=27,
        start_col=0,
        title="Risk Band Counts",
        table_name="DashboardBandCounts",
        formula_builder=lambda row, _column: (
            f'=COUNTIF({band_range},"{row["risk_band"]}")'
            if _column == "country_count"
            else None
        ),
        formats=formats,
    )
    band_chart = workbook.add_chart({"type": "column"})
    band_chart.add_series(
        {
            "name": "Countries",
            "categories": "=Dashboard!$A$30:$A$32",
            "values": "=Dashboard!$B$30:$B$32",
            "fill": {"color": "#2F80A8"},
            "border": {"none": True},
        }
    )
    band_chart.set_title({"name": "Countries by risk band"})
    band_chart.set_y_axis({"name": "Country count", "major_unit": 5})
    band_chart.set_legend({"none": True})
    band_chart.set_style(10)
    worksheet.insert_chart("D28", band_chart, {"x_scale": 1.06, "y_scale": 1.02})

    scenario_summary = (
        scenario_df.groupby("scenario", as_index=False)["scenario_tri_score"]
        .mean()
        .round(2)
    )
    _write_dashboard_formula_table(
        worksheet,
        scenario_summary,
        start_row=27,
        start_col=11,
        title="Scenario Comparison",
        table_name="DashboardScenarios",
        formula_builder=lambda row, column: (
            f'=AVERAGEIF(\'Scenario_Analysis\'!$E$2:$E$73,"{row["scenario"]}",\'Scenario_Analysis\'!$F$2:$F$73)'
            if column == "scenario_tri_score"
            else None
        ),
        formats=formats,
    )
    scenario_chart = workbook.add_chart({"type": "column"})
    scenario_chart.add_series(
        {
            "name": "Average TRI score",
            "categories": "=Dashboard!$L$30:$L$32",
            "values": "=Dashboard!$M$30:$M$32",
            "fill": {"color": "#D99A22"},
            "border": {"none": True},
        }
    )
    scenario_chart.set_title({"name": "Average score by aid-exit scenario"})
    scenario_chart.set_y_axis({"name": "TRI score (0-100)", "min": 0, "max": 100})
    scenario_chart.set_legend({"none": True})
    scenario_chart.set_style(10)
    worksheet.insert_chart("O28", scenario_chart, {"x_scale": 1.08, "y_scale": 1.02})

    stability = sensitivity_df.nsmallest(10, "classification_stability_pct")
    _write_dashboard_linked_table(
        worksheet,
        stability,
        [
            "country",
            "baseline_tri_score",
            "baseline_risk_band",
            "classification_stability_pct",
            "classification_unstable_flag",
        ],
        source_sheet="Sensitivity_Analysis",
        source_df=sensitivity_df,
        start_row=43,
        start_col=0,
        title="Least Stable Classifications",
        table_name="DashboardStability",
        formats=formats,
    )
    driver_frequency = (
        scored_df["top_risk_driver"]
        .value_counts()
        .reindex([DRIVER_LABELS[feature] for feature in RISK_FEATURES], fill_value=0)
        .rename_axis("weighted_driver")
        .reset_index(name="country_count")
    )
    _write_dashboard_formula_table(
        worksheet,
        driver_frequency,
        start_row=43,
        start_col=7,
        title="Weighted Driver Frequency",
        table_name="DashboardDriverFrequency",
        formula_builder=lambda row, column: (
            f'=COUNTIF({driver_range},"{row["weighted_driver"]}")'
            if column == "country_count"
            else None
        ),
        formats=formats,
    )
    worksheet.set_landscape()
    worksheet.fit_to_pages(1, 2)


def _write_dashboard_linked_table(
    worksheet,
    display_df: pd.DataFrame,
    columns: list[str],
    source_sheet: str,
    source_df: pd.DataFrame,
    start_row: int,
    start_col: int,
    title: str,
    table_name: str,
    formats: dict,
) -> None:
    worksheet.write(start_row, start_col, title, formats["section"])
    for col_offset, column in enumerate(columns):
        worksheet.write(start_row + 1, start_col + col_offset, column, formats["header"])
    for row_offset, (source_index, row) in enumerate(display_df.iterrows(), start=2):
        source_excel_row = source_df.index.get_loc(source_index) + 2
        for col_offset, column in enumerate(columns):
            source_col = source_df.columns.get_loc(column)
            formula = f"='{source_sheet}'!{xl_col_to_name(source_col)}{source_excel_row}"
            worksheet.write_formula(
                start_row + row_offset,
                start_col + col_offset,
                formula,
                _scenario_format(column, formats),
                row[column],
            )
    _add_table(
        worksheet,
        pd.DataFrame(columns=columns, index=range(len(display_df))),
        start_row=start_row + 1,
        start_col=start_col,
        table_name=table_name,
    )
    _apply_risk_band_formatting(
        worksheet,
        pd.DataFrame(columns=columns, index=range(len(display_df))),
        formats,
        row_offset=start_row + 1,
        col_offset=start_col,
    )


def _write_dashboard_formula_table(
    worksheet,
    df: pd.DataFrame,
    start_row: int,
    start_col: int,
    title: str,
    table_name: str,
    formula_builder,
    formats: dict,
) -> None:
    worksheet.write(start_row, start_col, title, formats["section"])
    for col_offset, column in enumerate(df.columns):
        worksheet.write(start_row + 1, start_col + col_offset, column, formats["header"])
    for row_offset, (_, row) in enumerate(df.iterrows(), start=2):
        for col_offset, column in enumerate(df.columns):
            formula = formula_builder(row, column)
            if formula:
                worksheet.write_formula(
                    start_row + row_offset,
                    start_col + col_offset,
                    formula,
                    _scenario_format(column, formats),
                    row[column],
                )
            else:
                worksheet.write(
                    start_row + row_offset,
                    start_col + col_offset,
                    row[column],
                    formats["body"],
                )
    _add_table(
        worksheet,
        pd.DataFrame(columns=df.columns, index=range(len(df))),
        start_row=start_row + 1,
        start_col=start_col,
        table_name=table_name,
    )


def _prepare_table_sheet(worksheet, df: pd.DataFrame, formats: dict, table_name: str) -> None:
    worksheet.freeze_panes(1, 3 if len(df.columns) > 15 else 0)
    worksheet.hide_gridlines(2)
    worksheet.set_row(0, 64 if len(df.columns) > 20 else 48)
    _format_columns(worksheet, df)
    _add_table(worksheet, df, start_row=0, start_col=0, table_name=table_name)
    _format_header_row(worksheet, df, formats)
    _apply_risk_band_formatting(worksheet, df, formats)
    _apply_score_formatting(worksheet, df, formats)


def _build_formats(workbook) -> dict:
    return {
        "title": workbook.add_format(
            {
                "bold": True,
                "font_size": 18,
                "font_color": "#1F2937",
                "align": "left",
                "valign": "vcenter",
            }
        ),
        "subtitle": workbook.add_format(
            {"font_size": 10, "font_color": "#5B6472", "valign": "vcenter"}
        ),
        "section": workbook.add_format(
            {"bold": True, "font_size": 12, "font_color": "#1F2937"}
        ),
        "header": workbook.add_format(
            {
                "bold": True,
                "bg_color": "#1F2937",
                "font_color": "#FFFFFF",
                "border": 0,
                "text_wrap": True,
                "valign": "bottom",
                "align": "left",
            }
        ),
        "body": workbook.add_format({"valign": "top"}),
        "label": workbook.add_format({"bold": True, "font_color": "#374151"}),
        "wrapped": workbook.add_format({"text_wrap": True, "valign": "top"}),
        "input": workbook.add_format(
            {
                "bg_color": "#EAF2F8",
                "font_color": "#0057B8",
                "num_format": "0.0000",
                "border": 1,
                "border_color": "#AFC7DD",
            }
        ),
        "input_total": workbook.add_format(
            {"bold": True, "bg_color": "#EAF2F8", "font_color": "#0057B8", "num_format": "0.0000"}
        ),
        "card_label": workbook.add_format(
            {
                "bold": True,
                "font_color": "#374151",
                "bg_color": "#E8EDF3",
                "border": 1,
                "border_color": "#C5CDD8",
                "align": "center",
                "valign": "vcenter",
                "text_wrap": True,
                "font_size": 9,
            }
        ),
        "card_number": workbook.add_format(
            {
                "bold": True,
                "font_size": 16,
                "font_color": "#111827",
                "bg_color": "#F7F9FB",
                "border": 1,
                "border_color": "#C5CDD8",
                "align": "center",
                "valign": "vcenter",
                "num_format": "0.0",
            }
        ),
        "card_text": workbook.add_format(
            {
                "bold": True,
                "font_size": 13,
                "font_color": "#111827",
                "bg_color": "#F7F9FB",
                "border": 1,
                "border_color": "#C5CDD8",
                "align": "center",
                "valign": "vcenter",
                "text_wrap": True,
            }
        ),
        "low": workbook.add_format({"bg_color": RISK_BAND_COLORS["Low transition risk"]}),
        "moderate": workbook.add_format(
            {"bg_color": RISK_BAND_COLORS["Moderate transition risk"]}
        ),
        "high": workbook.add_format({"bg_color": RISK_BAND_COLORS["High transition risk"]}),
        "score": workbook.add_format({"num_format": "0.00", "valign": "top"}),
        "risk_component": workbook.add_format({"num_format": "0.0000", "valign": "top"}),
        "contribution": workbook.add_format({"num_format": "0.0000", "valign": "top"}),
        "integer": workbook.add_format({"num_format": "#,##0", "valign": "top"}),
        "currency": workbook.add_format({"num_format": "$#,##0", "valign": "top"}),
        "percent": workbook.add_format({"num_format": "0.0%", "valign": "top"}),
        "ratio": workbook.add_format({"num_format": "0.00x", "valign": "top"}),
    }


def _excel_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    clean_df = df.copy()
    clean_df = clean_df.replace([pd.NA, float("inf"), float("-inf")], "")
    return clean_df.fillna("")


def _format_columns(worksheet, df: pd.DataFrame) -> None:
    width_overrides = {
        "country": 18,
        "region": 26,
        "year": 10,
        "data_source_note": 50,
        "recommended_policy_action": 52,
        "assumptions_notes": 62,
        "notes": 62,
        "description": 62,
        "imputed_fields": 30,
        "field": 46,
        "display_label": 40,
        "assumption_type": 22,
        "risk_band": 24,
        "baseline_risk_band": 24,
        "scenario_risk_band": 24,
        "program_cost_proxy": 20,
        "avoided_regression_benefit_proxy": 24,
        "estimated_net_benefit_proxy": 22,
        "benefit_cost_ratio_proxy": 18,
    }
    for col_index, column in enumerate(df.columns):
        sample_lengths = [len(str(value)) for value in df[column].head(100)]
        natural_width = max([len(str(column)), *sample_lengths], default=12) + 2
        width = width_overrides.get(column, min(max(natural_width, 13), 24))
        worksheet.set_column(col_index, col_index, width)


def _add_table(worksheet, df: pd.DataFrame, start_row: int, start_col: int, table_name: str) -> None:
    if len(df.columns) == 0:
        return
    worksheet.add_table(
        start_row,
        start_col,
        start_row + len(df),
        start_col + len(df.columns) - 1,
        {
            "name": _safe_table_name(table_name),
            "style": "Table Style Medium 2",
            "columns": [{"header": column} for column in df.columns],
        },
    )


def _safe_table_name(sheet_name: str) -> str:
    return "".join(char for char in sheet_name if char.isalnum())[:24] + "Table"


def _format_header_row(worksheet, df: pd.DataFrame, formats: dict) -> None:
    for col_index, column in enumerate(df.columns):
        worksheet.write(0, col_index, column, formats["header"])


def _apply_risk_band_formatting(
    worksheet,
    df: pd.DataFrame,
    formats: dict,
    row_offset: int = 0,
    col_offset: int = 0,
) -> None:
    risk_columns = [column for column in df.columns if "risk_band" in column]
    for column in risk_columns:
        col_index = df.columns.get_loc(column) + col_offset
        cell_range = xl_range(row_offset + 1, col_index, row_offset + len(df), col_index)
        for label, format_name in [
            ("Low", "low"),
            ("Moderate", "moderate"),
            ("High", "high"),
        ]:
            worksheet.conditional_format(
                cell_range,
                {
                    "type": "text",
                    "criteria": "containing",
                    "value": label,
                    "format": formats[format_name],
                },
            )


def _apply_score_formatting(worksheet, df: pd.DataFrame, formats: dict) -> None:
    for column in df.columns:
        col_index = df.columns.get_loc(column)
        if column in {"administrative_cost_rate"}:
            worksheet.set_column(col_index, col_index, None, formats["percent"])
        elif column.endswith("_weighted_contribution") or column in RISK_FEATURES:
            worksheet.set_column(col_index, col_index, None, formats["risk_component"])
        elif "cost" in column or "benefit" in column and "ratio" not in column:
            worksheet.set_column(col_index, col_index, None, formats["currency"])
        elif "score" in column or column.endswith("_pct"):
            worksheet.set_column(col_index, col_index, None, formats["score"])


def _scenario_format(column: str, formats: dict):
    if column == "administrative_cost_rate":
        return formats["percent"]
    if "cost" in column or ("benefit" in column and "ratio" not in column):
        return formats["currency"]
    if column.endswith("_risk"):
        return formats["risk_component"]
    if "score" in column or column.endswith("_pct"):
        return formats["score"]
    if column in {"beneficiary_proxy", "months_of_support", "country_count"}:
        return formats["integer"]
    if "ratio" in column:
        return formats["ratio"]
    if column in {"recommended_policy_action", "assumptions_notes"}:
        return formats["wrapped"]
    return formats["body"]


def _assumption_row_lookup(df: pd.DataFrame) -> dict[tuple[str, str], int]:
    return {
        (row["assumption_type"], row["field"]): index + 2
        for index, row in df.iterrows()
    }


def _model_output_column_index(column: str, scenario_df: pd.DataFrame) -> int:
    del scenario_df
    ordered_front = [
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
    if column in ordered_front:
        return ordered_front.index(column)
    model_columns = [
        "data_source_note",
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
        "missing_indicator_count",
        "imputed_fields",
        "data_quality_flag",
        *RISK_FEATURES,
        "average_component_risk",
        *[f"{feature}_weighted_contribution" for feature in RISK_FEATURES],
    ]
    return len(ordered_front) + model_columns.index(column)
