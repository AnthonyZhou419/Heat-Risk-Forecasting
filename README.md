# Heat-Risk Forecasting for Austin, TX

This project aims to forecast tomorrow's heat index and whether it's a heat-risk day in Austin using nearly 27 years of daily weather data (2000–2026) from NOAA, using two ML models; XGBoost and AdaBoost.

Built as part of the SHADE heat-risk project with the Aggie Data Science Club. This repository contains my part: the XGBoost and AdaBoost models.

## Results (test period Nov 2022 – Nov 2026)

Each model is compared with a baseline: That tomorrow will be the same as today.

**Tomorrow's heat index (regression)**

| Model | RMSE (°F) | MAE (°F) | R² |
|---|---|---|---|
| Baseline (tomorrow = today) | 7.94 | 5.56 | 0.82 |
| XGBoost | 6.81 | 5.06 | 0.87 |
| AdaBoost | 6.91 | 5.23 | 0.86 |

**Will tomorrow be a heat-risk day? (classification)**

| Model | Precision | Recall | F1 | Heat-risk days caught (of 281) | False positives |
|---|---|---|---|---|---|
| Baseline (tomorrow = today) | 0.79 | 0.79 | 0.79 | 221 | 60 |
| XGBoost | 0.71 | 0.90 | 0.80 | 254 | 102 |
| AdaBoost | 0.73 | 0.92 | 0.81 | 257 | 95 |

**Takeaways**
- The heat-index forecast beats the baseline by about 14% on RMSE (6.81 vs. 7.94 °F) and about 9% on MAE (5.06 vs. 5.56 °F). RMSE weighs large misses more heavily, so the bigger RMSE gain means the models help most on days when the weather changes sharply.
- The heat-risk classifiers are only slightly better than the baseline overall (F1 0.80–0.81 vs. 0.79), but they make a different tradeoff: they catch 33–36 more heat-risk days than the baseline, at the cost of 35–42 more false positives. Austin heat comes in multi-day spells, so "today was hot" already predicts tomorrow well.
- Accuracy is about 92% for every model, including the baseline. Heat-risk days are only about 13% of all days, so accuracy says little here. Precision, recall and F1 are the useful measures.
- Forecasting the change fixed a ceiling on the hottest days. When the regressors predicted the heat index directly, they never went above about 110 °F, so on test days above 108 °F XGBoost was 4.4 °F too low on average. Days that hot were uncommon in the training years (about 5% of days) but twice as common in the test period (about 11%), and tree models can't predict beyond the values they were trained on. The models now predict the change from today and add it to today's heat index, which cut the error on those days to 3.0 °F (the baseline's is 2.4 °F) and improved the overall RMSE from 6.94 to 6.81 °F.

## Charts

### Forecast vs. actual heat index
![Forecast vs. actual](outputs/regression_predicted_vs_actual.png)

Each dot is one test day. Dots on the dashed line are perfect forecasts. Both models follow the line across the whole range, including the hottest days. The widest spread is on cool days, when cold fronts can drop the heat index sharply from one day to the next.

### Summer 2026, day by day
![Summer 2026 forecast](outputs/summer_forecast.png)

The most recent complete summer in the data. The baseline (gray) is just the actual line shifted one day, so it always reacts a day late. XGBoost (blue) mostly stays close to the baseline and adjusts it, pulling the forecast toward the next day's change. Over this summer the two were about even (average miss 3.1 °F each). In September the model expected the usual seasonal cool-down and ran about 2 °F low while the heat continued; September 2026 had 24 heat-risk days.

### Heat-risk confusion matrices
![Confusion matrices](outputs/confusion_matrices.png)

Rows are what happened and columns are what was predicted. Both models catch more heat-risk days than the baseline (254 and 257 vs. 221 of 281) but produce more false positives (102 and 95 vs. 60).

### Choosing the warning cutoff
![Warning cutoff tradeoff](outputs/warning_cutoff_tradeoff.png)

A heat-risk warning goes out when the model's probability is above the cutoff. Lowering the cutoff catches more heat-risk days but produces more false positives. The dashed line marks the cutoff picked on the validation years (0.30), which catches 254 days with 102 false positives. A stricter cutoff of 0.79 would catch 214 days with only 50 false positives.

### Feature importance
![Feature importance](outputs/feature_importance.png)

Importance is each feature's share of the model's total, so each panel adds up to 1.

- **Classifiers (right):** both rely mostly on today's maximum heat index and temperature, which is why they behave so much like "tomorrow = today".
- **Regressors (left):** these predict the change in heat index from today to tomorrow, so their features answer a different question. They spread their importance across many features. XGBoost leans most on season, which tells it whether temperatures are generally rising (spring) or falling (fall). AdaBoost leans most on the daily temperature range. Temperature range, pressure and precipitation can all signal a front moving in, which is when the biggest day-to-day changes happen.

## Defining a heat-risk day

A day counts as a heat-risk day if either:
- its maximum heat index is at least 105 °F (the National Weather Service "danger" level), or
- its high temperature is at least 101 °F, the 95th percentile of daily highs in the training years.

The maximum heat index is calculated with the [NWS heat index formula](https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml), using the daily high and the humidity at that temperature. That humidity is estimated from the day's average dew point.

Both models predict tomorrow using only information available by the end of today.

### How often heat-risk days happen

<p align="center">
  <img src="outputs/heat_risk_heatmap.png" alt="Heat-risk days by month, 2000–2026" width="450">
</p>

Heat-risk days occur from May to October, mostly in July and August. The hottest years were 2023, 2011, 2026 and 2022, each with 80+ heat-risk days. Recent years have more of them: an average of 63 per year in 2019–2025, compared with 42 in 2000–2018. That shift is part of why the models, trained on 2000–2018, under-forecast the hottest days in the test period.

## Method

- **Data:** daily weather for Austin Camp Mabry, Austin's official climate station, from NOAA's National Centers for Environmental Information (9,823 days, Jan 2000 – Nov 2026). `prepare_data.py` downloads and builds it:
  - Daily high, low and precipitation: [GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily), station USW00013958
  - Average temperature, dew point, humidity, sea-level pressure and visibility: [GHCNh](https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly) hourly observations, averaged into daily values
  - The engineered features (7-day averages, previous-day values, squared and interaction terms, season) follow the club's original preprocessing. The club's original dataset (1999–2023) had no documented source, so it was replaced with this one.
- **Time-ordered split** (no shuffling, so the models never see the future):

  | Set | Dates |
  |---|---|
  | Train (70%) | Jan 2000 – Oct 2018 |
  | Validation (15%) | Oct 2018 – Nov 2022 |
  | Test (15%) | Nov 2022 – Nov 2026 |

- **Features (23):** today's temperatures, humidity, dew point, pressure, visibility, precipitation, 7-day averages, the previous day's values, a few squared and interaction terms, month, day of year, season, today's maximum heat index, and today's heat-risk status.
- **Models:** XGBoost and AdaBoost, each as a regressor (heat index) and a classifier (heat risk). The regressors predict the change in heat index from today to tomorrow, and the forecast is today's value plus that change.
- **Class imbalance:** handled with `scale_pos_weight` (XGBoost) and `class_weight='balanced'` (AdaBoost).
- **Tuning:** grid search with `TimeSeriesSplit` (5 folds), so each fold trains on earlier years and scores on later ones.
- **Warning cutoff:** instead of the default 0.5, each classifier uses the probability cutoff that gave the best F1 on the validation years (0.30 for XGBoost, 0.54 for AdaBoost). That same cutoff is then applied to the test years.

## Repository structure

```
├── prepare_data.py             # downloads NOAA data, cleans it, builds features and splits
├── xgboost_adaboost_model.py   # targets, training, tuning, evaluation, plots
├── data/raw/                   # NOAA daily records, hourly averages, cleaned daily data
├── data/processed/             # train, validation and test CSVs
├── models/                     # saved models (.pkl)
└── outputs/                    # predictions (.csv) and charts (.png)
```

## How to run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
python prepare_data.py
python xgboost_adaboost_model.py
```

`prepare_data.py` only needs to run once, or again to pull newer NOAA data. Newer data extends the test period, so the results will change slightly. The model script rebuilds everything in `models/` and `outputs/`, and its results repeat exactly from run to run because all random seeds are fixed (`random_state=42`).

## Limitations and next steps

- One day ahead is hard to beat: Forecasting 2–3 days ahead, where "same as today" gets worse, is where the models are most likely to add value.
- The start of a heat spell matters most: The baseline always misses the first hot day of a spell. Scoring those days separately would show whether the models give useful warning.
- Missing a dangerous day is worse than a false positive: The cutoff is tuned for F1. A warning system might prefer an even lower cutoff that catches more heat-risk days.
- The hottest days are still slightly under-forecast: On test days above 108 °F, XGBoost is 2.6 °F lower on average and a bit less accurate than the baseline. Austin's hottest days have become more common than in the training years, so giving recent years more weight could help.
- Daily heat index: The heat index uses the daily high and the day's average dew point, not the actual humidity at the hottest hour.
