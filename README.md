# Transition Risk Index, TRI: A Python and Excel Decision Model for Aid Exit Risk

## 1. Project Overview

The Transition Risk Index, or TRI, is a prototype decision-support model for estimating economic transition risk when financial aid, UBI-style support, or social assistance is reduced or withdrawn.

Most aid models focus on whether support works while it is active. TRI asks a different operational question: when can support be safely tapered without creating a high risk of economic regression?

The repository contains the Python model, a formula-driven Excel workbook, sensitivity tests, scenario analysis, and a methodology note.

## 2. Problem

Aid programs often measure delivery, participation, and short-term outcomes. Fewer tools help policymakers or program teams estimate whether individuals, youth populations, or regions are ready for support to be tapered.

Poorly timed withdrawal can create transition risk: youth may be disconnected from education and work, households may face high dependency pressure, and inflation or poverty exposure may make a short taper unsafe.

TRI is not a poverty prediction model. It is a transparent scoring and scenario framework for thinking about aid exit risk.

## 3. What The Model Does

TRI converts economic, education, and labor-market indicators into normalized 0-1 risk components, then combines them into a 0-100 transition risk score.

For each country or region, the model outputs:

- Weighted TRI score
- Equal-weight benchmark score
- Low, moderate, or high transition risk band
- Top and second risk drivers based on weighted contribution to TRI
- Recommended policy action
- Sensitivity stability under weight changes
- Scenario outcomes under different aid-exit designs

TRI does not output a probability of regression. The repository has no labeled post-support outcome with which to estimate or calibrate such a probability.

## 4. Technical Stack

Python:

- pandas
- numpy
- matplotlib
- xlsxwriter
- requests

Excel:

- Formula-driven scoring and scenario calculations
- Conditional formatting
- Filterable model output tables
- Scenario analysis tabs
- Model assumptions and data dictionary tabs
- Native ranking, risk-band, and scenario charts

## 5. Model Pipeline

Raw indicators -> cleaned dataset -> normalized features -> TRI scoring -> sensitivity testing -> scenario simulation -> Excel dashboard

Run the pipeline:

```bash
python run_pipeline.py
```

Strict World Bank WDI fetch:

```bash
python run_pipeline.py --source wdi
```

In strict `wdi` mode, a failed or incomplete World Bank request stops the run. It never substitutes sample data. To allow fallback, use:

```bash
python run_pipeline.py --source auto
```

The default command uses the included sample dataset so the repository runs reproducibly without internet access.

## 6. Key Features

- Composite index construction
- Normalized risk features
- Reverse-coded features where lower raw values imply higher risk
- Weighted and equal-weight benchmark scoring
- Risk band classification
- Weighted-contribution driver identification
- Policy action recommendation rules
- Scenario simulation for aid withdrawal and tapering
- Random and one-at-a-time sensitivity testing
- Formula-driven Excel model export with native charts
- Static PNG charts
- Data dictionary and model assumptions documentation

## 7. Why Excel And Python

Python handles repeatable analytical processing: data loading, validation, feature engineering, scoring, simulation, and chart creation.

Excel provides a review interface for policy and program teams. It contains the rankings, assumptions, weighted contributions, sensitivity results, and scenario comparisons. Blue cells on `Model_Assumptions` are editable inputs; downstream score and scenario cells are formulas.

Python performs data preparation, scoring, simulation, and chart creation. Excel exposes model inputs, formulas, and results for review.

## 8. Data Note

The repository includes a sample dataset at:

```text
data/sample/sample_tri_dataset.csv
```

The sample dataset contains synthetic demonstration values chosen to span plausible macro-development ranges. They are not official observations and should not be cited as country statistics.

An optional World Bank WDI fetch path is implemented in `src/data_loader.py`. The default pipeline uses the sample dataset so it can run without network access. Explicit WDI mode stops on request or coverage failure. The `--source auto` option permits fallback and labels the resulting source `sample_fallback_after_wdi_failure`.

Missing values are not hidden. The loader writes:

```text
data/processed/missingness_report.csv
```

Numeric missing values are filled with the regional median first, then the global median if a regional value is unavailable. Rows with imputed fields are flagged in the processed dataset.

## 9. TRI Weighting

The weighted TRI model uses explicit assumptions:

| Risk component | Weight |
|---|---:|
| NEET risk | 25% |
| Youth unemployment risk | 15% |
| Poverty risk | 15% |
| Education gap risk | 10% |
| Labor-market weakness | 10% |
| Inflation or cost-of-living pressure | 10% |
| Dependency pressure | 10% |
| Income weakness | 5% |

For each observation, TRI is the sum of normalized component risk multiplied by its model weight. The top risk driver is the component with the largest weighted contribution, not necessarily the largest normalized component value.

Risk bands:

| TRI score | Band |
|---:|---|
| 0-30 | Low transition risk |
| >30-60 | Moderate transition risk |
| >60-100 | High transition risk |

Recommended actions:

- Low risk: taper support over 3 months with light monitoring.
- Moderate risk: taper support over 6-9 months with employment or education support.
- High risk: extend support for 12 months and pair aid with labor-market intervention, training, or targeted case management.

## 10. Outputs

The pipeline creates:

```text
outputs/TRI_dashboard.xlsx
outputs/tri_rankings.csv
outputs/tri_sensitivity_results.csv
outputs/tri_scenario_results.csv
outputs/charts/tri_top_10_risk.png
outputs/charts/risk_band_distribution.png
outputs/charts/risk_driver_frequency.png
outputs/charts/scenario_comparison.png
outputs/charts/sensitivity_stability.png
outputs/charts/model_pipeline.png
```

The analytical method, equations, provenance rules, and limitations are documented in [`docs/model_methodology.md`](docs/model_methodology.md).

## 11. Quality Checks

The repository includes unit tests and a GitHub Actions workflow. The checks cover weighted driver selection, score reconciliation, strict WDI failure behavior, labeled automatic fallback, workbook formulas, and native Excel chart objects.

Run them locally after generating the workbook:

```bash
python -m unittest discover -s tests -v
```

## 12. Limitations

This project is intentionally framed as a prototype.

- It is a prototype index and scenario model, not a fully validated predictive model.
- The included dataset is synthetic sample data unless the optional WDI fetch is used.
- Some real-world indicators have missing coverage and require transparent imputation.
- TRI scores and risk bands are not empirical probabilities.
- The model weights are assumption-driven and should be reviewed with policy experts.
- Country-level macro indicators are useful for an early-stage index model, but household-level transition decisions require more granular data.
- The scenario cost-benefit calculations are directional proxies, not fiscal forecasts.

## 13. Future Work

Future versions could extend TRI by:

- Adding real household-level LSMS data
- Adding DHS, ILO, and administrative program data
- Creating a real labeled target for observed post-support regression
- Testing logistic regression once labeled outcomes exist
- Testing random forest and gradient boosting models
- Validating scores against observed post-support outcomes
- Segmenting results by gender, youth status, household composition, and location
- Building a Streamlit or Power BI dashboard
- Adding model governance documentation and expert weight calibration
