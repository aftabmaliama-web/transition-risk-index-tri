# Transition Risk Index: Model Methodology

## Abstract

The Transition Risk Index (TRI) is a transparent prototype for examining the
risk that economic conditions may deteriorate when financial aid or social
support is reduced. It combines normalized labor-market, poverty, education,
inflation, dependency, and income indicators into an assumption-driven score.
TRI is a decision-support framework, not a causal estimate, household
eligibility rule, or validated prediction of post-support regression.

## Research Question

The model asks: under current economic and labor-market conditions, where may
support withdrawal face greater transition risk, and which weighted factors
contribute most to that assessment?

The unit of analysis in the published sample is a country. Country-level
results can support comparative research and model development, but they do
not establish the readiness of an individual household or beneficiary.

## Data Provenance

The default dataset in `data/sample/sample_tri_dataset.csv` is synthetic. Its
values are designed to resemble plausible macro-development ranges, but they
are not observations and must not be represented as official country data.
The sample exists so the complete pipeline can be reproduced offline.

The optional live path queries the World Bank Indicators API v2. The API gives
programmatic access to World Development Indicators and other data sources:

https://datahelpdesk.worldbank.org/knowledgebase/articles/889392

TRI's WDI path requests the latest non-missing observation within 2021-2024
for each selected indicator and country. Indicator years may therefore differ
within one country row. The row's `year` is the maximum selected indicator
year, while the source note explains that latest-available values were used.
This is a limitation of a cross-sectional prototype and should be replaced by
an explicit reference-period policy in confirmatory research.

The youth NEET concept is the share of youth outside employment, education,
and training. ILOSTAT documents both its definition and interpretation:

https://ilostat.ilo.org/data/snapshots/youth-neet-rate/

The World Bank indicator page used by the live path is:

https://data.worldbank.org/indicator/SL.UEM.NEET.ZS

## Provenance Controls

Three source modes are available:

1. `sample` loads only the committed synthetic dataset.
2. `wdi` requires a successful live WDI request. Any request, response, or
   schema failure stops the run; sample data are never substituted.
3. `auto` tries WDI and permits sample fallback only when the WDI path fails.
   The resulting source label is `sample_fallback_after_wdi_failure`.

A run requested in `wdi` mode therefore cannot complete with synthetic data.

## Missing Data

Required descriptive fields are validated. Numeric missing values are imputed
first with the observation's regional median and then, if that is unavailable,
with the global median. The processed dataset records the number and names of
imputed fields. A separate missingness report records pre-imputation counts,
percentages, and handling rules.

Median imputation supports pipeline completeness but understates uncertainty.
It should be replaced or supplemented by multiple imputation, explicit
missingness indicators, or complete-case sensitivity checks when real outcome
data become available.

## Feature Engineering

Each model indicator is converted to a risk component from 0 to 1 using
5th-95th percentile-clipped min-max scaling. For indicators where a higher raw
value implies greater risk:

```text
risk_i = clip((x_i - q05) / (q95 - q05), 0, 1)
```

For indicators where a lower raw value implies greater risk, the normalized
value is reverse coded:

```text
risk_i = 1 - clip((x_i - q05) / (q95 - q05), 0, 1)
```

If the lower and upper bounds are equal, the component is assigned 0.5. The
pipeline publishes the exact bounds used for every run.

## Composite Score

TRI is a weighted additive index:

```text
TRI = 100 * sum(weight_j * risk_j)
```

The baseline weights are NEET risk 25%; youth unemployment 15%; poverty 15%;
education gap 10%; labor-market weakness 10%; inflation 10%; dependency 10%;
and income weakness 5%. Weights sum to 1.00.

The equal-weight score is retained as a benchmark. TRI does not report a
probability because no labeled post-support outcome is available for
estimation or calibration.

## Risk Drivers

The top and second risk drivers are selected from each component's weighted
contribution (`weight_j * risk_j`). Ranking raw normalized components would
ignore the model weights and could identify a factor that contributes less to
the final TRI score.

## Risk Bands and Policy Rules

Scores from 0 through 30 are classified as low transition risk; scores above
30 through 60 as moderate; and scores above 60 as high. The associated policy
actions are transparent decision rules, not treatment-effect estimates. They
should be reviewed by policy experts and tested against operational outcomes
before use in real allocation decisions.

## Sensitivity Analysis

Random sensitivity testing draws nearby weight sets from a Dirichlet
distribution centered on the baseline weights. The published output reports
the mean, standard deviation, minimum, maximum, most common band, and share of
simulations retaining the baseline band. A one-at-a-time analysis separately
raises and lowers each weight by 20% and renormalizes the full weight vector.

These checks evaluate weight sensitivity. They do not capture sampling error,
measurement error, uncertainty from imputation, or structural uncertainty in
the choice of indicators and functional form.

## Scenario Analysis

The rapid withdrawal, gradual taper, and targeted extension scenarios apply
explicit coefficients to the baseline TRI components. Cost, benefit, and
beneficiary figures are scale proxies. They are included to make trade-offs
inspectable, not to forecast budgets or causal benefits. Every coefficient is
published in `Model_Assumptions` and `outputs/tri_scenario_assumptions.csv`.

## Excel Implementation

The workbook separates raw data, processed features, model output, sensitivity
results, scenario analysis, assumptions, definitions, and the dashboard.
Normalized features, weighted contributions, TRI scores, risk bands, driver
labels, scenarios, dashboard summaries, and chart source ranges are linked by
Excel formulas. Blue cells on `Model_Assumptions` identify editable parameters.
The workbook has no volatile generation timestamp.

## Reproducibility

From a clean clone:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --source sample
python -m unittest discover -s tests -v
```

The random sensitivity analysis uses a fixed seed by default. Generated CSVs,
PNG charts, and the Excel workbook are committed so that a reviewer can inspect
results without rerunning the pipeline.

## Validation Status

TRI has internal reproducibility checks, formula checks, and sensitivity tests.
It has not been externally validated against observed outcomes after aid exit.
Before operational use, the model needs a defined target, temporal validation,
subgroup fairness analysis, expert review, outcome monitoring, and governance
for threshold and weight changes.
