# House Price Analysis and Chronological Prediction

This project examines transaction prices around the Brexit referendum, formal withdrawal and the end of the transition period. A second part estimates transaction prices from property and location characteristics using earlier observations.

## Dataset

The supplied archive contains 1,204,763 transactions dated from 1 January 2010 to 25 April 2023. All recorded prices are positive, dates are valid and transaction identifiers are present and unique.

The columns correspond to the schema described in [HM Land Registry's Price Paid Data guidance](https://www.gov.uk/guidance/about-the-price-paid-data). The official collection covers England and Wales. The exact source extract, sampling procedure and redistribution terms for this archive have not been established, so the sample is not represented as the complete UK housing market.

## Price changes

| Period | Transactions | Median price |
| --- | ---: | ---: |
| Before the referendum | 527,445 | £188,500 |
| Referendum to withdrawal | 374,137 | £226,000 |
| Transition period | 82,689 | £249,950 |
| Post-transition | 220,492 | £270,000 |

The boundaries are 23 June 2016, 31 January 2020 and 1 January 2021. These are nominal prices of transacted properties, not changes in a constant-quality index. Property mix, inflation, interest rates, housing supply and the pandemic can all affect the observed patterns.

## Chronological evaluation

| Partition | Dates | Records |
| --- | --- | ---: |
| Training | 2010–2020 | 984,271 |
| Validation | 2021 | 121,434 |
| Test | January 2022–25 April 2023 | 99,058 |

Preprocessing and model fitting use the training period only. The validation year selects regularisation; the test period is not used for model selection.

| Model | MAE | Median absolute error | R² |
| --- | ---: | ---: | ---: |
| Global median | £228,336 | £104,000 | -0.035 |
| Historical district and property-type median | £172,821 | £75,000 | 0.049 |
| Log-price Ridge regression | £140,442 | £52,184 | 0.080 |

The large gap between mean and median absolute errors, and the modest R², motivate further investigation of the price distribution and transaction mix.

The extended analysis compares recent local medians and nonlinear gradient boosting against the earlier baselines. It distinguishes standard residential transactions from other or additional entries using the documented category and property-type codes. It also calculates error concentration and annual price summaries with fixed reference county/property-type weights, subject to a minimum coverage rule. These outputs support an examination of composition and model behaviour; they are not causal estimates of Brexit.

## Reproduce the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests
python housing_audit.py
python housing_model.py
python housing_extended.py
python housing_report.py
```

The self-contained report in `results/housing-report.html` presents the source audit and initial chronological model results. Its monthly chart has selectable measures and the underlying table can be filtered by calendar year. The report is separate from the extended model experiment.

Aggregate results are written to `results/`. The original archive is read directly without extracting address-level data. No individual predictions or addresses are exported.

[Source audit and chronological model verification](https://github.com/LeonardLeo/Creating-a-Predictive-Model-and-Analyzing-the-Impact-of-Brexit-on-UK-House-Prices/actions/runs/47898988947)
