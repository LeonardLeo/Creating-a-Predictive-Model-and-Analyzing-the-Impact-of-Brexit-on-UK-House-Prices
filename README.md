# House Prices and Brexit

I originally looked at average house prices before the Brexit referendum, during the negotiations and after the UK left the EU. I also compared several regression models to see how accurately I could estimate the price of a property.

Returning to the project, I wanted to understand why the averages changed so much in certain periods and whether models trained on earlier transactions would work on later sales.

## House prices from 2010 to 2023

![Monthly median transaction prices and Brexit event dates](docs/screenshots/history_1440.jpg)

The dataset contains 1,204,763 transactions from 1 January 2010 to 25 April 2023. I used the actual referendum and withdrawal dates to divide the records into four periods.

| Period | Transactions | Median price |
| --- | ---: | ---: |
| Before the referendum | 527,445 | £188,500 |
| Referendum to withdrawal | 374,137 | £226,000 |
| Transition period | 82,689 | £249,950 |
| Post-transition | 220,492 | £270,000 |

The median price increased across these periods. However, the types of properties sold and the locations of those sales also changed. Comparing the raw averages alone does not tell us how much of the increase was attributable to Brexit.

The report lets you switch between monthly mean prices, median prices and transaction counts, and inspect the measurements for an individual year.

## Changes in the types of transactions

![Annual prices by transaction category and fixed-mix price comparison](docs/screenshots/mix_1440.jpg)

I separated standard residential sales from other or additional transactions using the recorded property type and transaction category. The distinction matters because the latter group includes some exceptionally high prices. The mean can be much higher than the median.

In 2022, for example, the median price for standard residential transactions was £282,000, while the other or additional group had a median of £213,458 and a mean of £559,491.

I also calculated a series using fixed county and property-type weights from 2010–2015. The reference contains 440 groups with at least 20 transactions each. For each subsequent year, I compare prices within the available reference groups and require at least 90% of the original weights to be represented.

The resulting index reached 154.5 in 2022 relative to the reference value of 100. I did not calculate a value for 2023 because the partial year's records covered only 77.2% of the reference weights. This calculation accounts for two observed aspects of the transaction mix; it does not measure changes in the value of identical properties.

## Estimating property prices

![Comparison of prediction errors and their concentration by transaction group](docs/screenshots/errors_1440.jpg)

The original regression experiment used a random train/test split. I changed the evaluation to a chronological one, training the models on transactions from 2010 to 2020, using 2021 for validation and keeping the remaining records for testing.

| Model | Test MAE | Median absolute error | R² |
| --- | ---: | ---: | ---: |
| Global median | £228,336 | £104,000 | -0.035 |
| Historical local median | £172,821 | £75,000 | 0.049 |
| Recent local median | £153,404 | £58,000 | 0.051 |
| Log-price Ridge regression | £140,442 | £52,184 | 0.080 |
| Histogram gradient boosting | £149,185 | £54,917 | 0.062 |

Ridge regression had the lowest validation MAE and was selected before the test results were used. The nonlinear model did not improve on it in this experiment; it was trained on a reproducible sample of 300,000 earlier transactions.

What stood out was the difference between the mean and median absolute errors. I investigated this by looking at the two transaction groups separately.

| Transaction group | Test records | MAE | R² | Share of squared error |
| --- | ---: | ---: | ---: | ---: |
| Standard residential | 85,025 | £104,066 | 0.473 | 7.69% |
| Other or additional | 14,033 | £360,847 | 0.015 | 92.31% |

Other or additional transactions make up just over 14% of the test set but account for more than 92% of the squared error. Across the full test set, the 1% of records with the largest absolute errors contribute 96.6% of squared error. I retained these observations in the overall evaluation rather than removing them to obtain better scores.

The results suggest that estimating prices for these different transaction groups may require different approaches and more information about the properties involved.

## Mobile

<p align="center">
  <img src="docs/screenshots/history_390.jpg" width="290" alt="Monthly transaction history on mobile" />
  <img src="docs/screenshots/mix_390.jpg" width="290" alt="Transaction mix and fixed-weight index on mobile" />
</p>
<p align="center">
  <img src="docs/screenshots/errors_390.jpg" width="290" alt="Model errors on mobile" />
  <img src="docs/screenshots/method_390.jpg" width="290" alt="Data and methodology on mobile" />
</p>

## Data and evaluation

![Source coverage and chronological evaluation method](docs/screenshots/method_1440.jpg)

The [dataset archive](Datasets.zip) contains the original UK_Housing_Data.csv file. Its fields correspond to the [HM Land Registry Price Paid Data schema](https://www.gov.uk/guidance/about-the-price-paid-data), whose official collection covers England and Wales. The exact extract and sampling procedure are not established, so I have not treated the supplied file as the entire UK market.

The source audit found no missing or duplicate transaction IDs, invalid dates or non-positive prices. The models use property type, transaction category, county, district, outward postcode, tenure, new-build status and calendar features.

There are 984,271 training records, 121,434 validation records and 99,058 test records. Preprocessing and model fitting take place on the training period. The models estimate transaction prices from the supplied characteristics; they are not forecasts of future house prices.

The study uses nominal prices. Inflation, interest rates, housing supply, changes in transaction mix and the pandemic could all affect the observed price changes around Brexit. The analysis does not isolate a causal Brexit effect.

## Running the project

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests
python housing_audit.py
python housing_model.py
python housing_extended.py
python housing_report.py
```

Open `results/housing-report.html` in a browser. The report works offline and contains only aggregate data. The original Python scripts, notebook and figures are retained in the [Python File](Python%20File) folder.

All 16 automated tests and 12 browser view checks passed in the [validation run](https://github.com/LeonardLeo/Creating-a-Predictive-Model-and-Analyzing-the-Impact-of-Brexit-on-UK-House-Prices/actions/runs/47922167665). The eight screenshots above were captured during that run.
