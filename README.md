# Heat-Risk Forecasting for Austin, TX

This project aims to forecast tomorrow's heat index and whether it's a heat-risk day in Austin using 25 years of daily weather data (1999–2023), using two ML models; XGBoost and AdaBoost.

Built as part of the SHADE heat-risk project with the Aggie Data Science Club. This repository contains my part: the XGBoost and AdaBoost models.

## Results (test years 2020–2023)

Each model is compared with a baseline: That tomorrow will be the same as today.

**Tomorrow's heat index (regression)**

| Model | RMSE (°F) | MAE (°F) | R² |
|---|---|---|---|
| Baseline (tomorrow = today) | 7.93 | 5.63 | 0.82 |
| XGBoost | 6.78 | 5.04 | 0.87 |
| AdaBoost | 6.94 | 5.28 | 0.86 |

**Will tomorrow be a heat-risk day? (classification)**

| Model | Precision | Recall | F1 | Heat-risk days caught (of 214) | False alarms |
|---|---|---|---|---|---|
| Baseline (tomorrow = today) | 0.80 | 0.80 | 0.80 | 171 | 43 |
| XGBoost | 0.78 | 0.81 | 0.80 | 173 | 48 |
| AdaBoost | 0.79 | 0.81 | 0.80 | 173 | 46 |

**Takeaways**
- The heat-index forecast beats the baseline by about 14% on RMSE (6.78 vs. 7.93 °F) and about 10% on MAE (5.04 vs. 5.63 °F). RMSE weighs large misses more heavily, so the bigger RMSE gain means the models help most on days when the weather changes sharply.
- The heat-risk classifier ties the baseline. Austin heat comes in multi-day spells, so "today was hot" already predicts tomorrow very well. The feature importances show both classifiers rely mostly on today's high temperature.
- Accuracy is about 93% for every model, including the baseline. Heat-risk days are only about 6% of days, so accuracy says little here. Precision, recall and F1 are the useful measures.
- Forecasting the change fixed a ceiling on the hottest days. At first the regressors predicted the heat index directly and never went above about 108 °F, so on test days above 108 °F XGBoost was 4.8 °F too low on average. Days that hot were rare in the training years (about 2% of days) but common in 2020–2023 (about 9%), and tree models can't predict beyond the values they were trained on. The models now predict the **change** from today and add it to today's heat index, which cut the error on those days to 2.8 °F (the baseline's is 2.4 °F) and improved the overall RMSE from 6.97 to 6.78 °F.

## Charts

### Forecast vs. actual heat index
![Forecast vs. actual](outputs/regression_predicted_vs_actual.png)

Each dot is one test day. Dots on the dashed line are perfect forecasts. Both models follow the line across the whole range, including the hottest days. The widest spread is on cool days, when cold fronts can drop the heat index sharply from one day to the next.

### Summer 2023, day by day
![Summer 2023 forecast](outputs/summer_2023_forecast.png)

The baseline (gray) is just the actual line shifted one day, so it always reacts a day late. XGBoost (blue) mostly stays close to the baseline and adjusts it, pulling the forecast toward the next day's change. It still tends to come in a little low at the very peaks of the June–August heat waves.

### Heat-risk confusion matrices
![Confusion matrices](outputs/confusion_matrices.png)

Rows are what happened and columns are what was predicted. The three are nearly identical: each model catches 2 more heat-risk days than the baseline (173 vs. 171) but raises 3–5 more false alarms.

### Choosing the warning cutoff
![Warning cutoff tradeoff](outputs/warning_cutoff_tradeoff.png)

A heat-risk warning goes out when the model's probability is above the cutoff. Lowering the cutoff catches more heat-risk days but raises more false alarms. The dashed line marks the cutoff picked on the validation years (0.79). A warning system that cares more about not missing dangerous days would pick a lower one, for example catching about 200 of 214 days at the cost of roughly 100 false alarms.

### Feature importance
![Feature importance](outputs/feature_importance.png)

Importance is each feature's share of the model's total, so each panel adds up to 1.

- **Classifiers (right):** both rely mostly on today's high and average temperature, which is why they behave so much like "tomorrow = today".
- **Regressors (left):** these predict the change in heat index from today to tomorrow, so their features answer a different question. They spread their importance across many features. XGBoost leans most on season, which tells it whether temperatures are generally rising (spring) or falling (fall). AdaBoost leans most on the daily temperature range. Temperature range, pressure and precipitation can all signal a front moving in, which is when the biggest day-to-day changes happen.

## Defining a heat-risk day

A day counts as a heat-risk day if either:
- its maximum heat index is at least 105 °F (the National Weather Service "danger" level), or
- its high temperature is at least 99.7 °F, the 95th percentile of daily highs in the training years.

The maximum heat index is calculated with the [NWS heat index formula](https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml), using the daily high and the humidity at that temperature. That humidity is estimated from the dew point, because the dataset only has daily average humidity.

Both models predict tomorrow using only information available by the end of today.

### How often heat-risk days happen

<p align="center">
  <img src="outputs/heat_risk_heatmap.png" alt="Heat-risk days by month, 1999–2023" width="450">
</p>

Heat-risk days only occur from May to September, mostly in July and August. Hot summers like 2009, 2011, 2022 and 2023 stand out, and recent summers have more of them, often starting in June. That shift is part of why the models, trained on 1999–2016, under-forecast the hottest days in 2020–2023.

## Method

- Data: daily weather for Austin, TX, 1999–2023 (about 9,000 days after cleaning), provided by the Aggie Data Science Club.
- Time-ordered split (no shuffling, so the models never see the future):

  | Set | Dates |
  |---|---|
  | Train | 1999 – Apr 2016 |
  | Validation | Apr 2016 – Jan 2020 |
  | Test | Jan 2020 – Sep 2023 |

- **Features (23):** today's temperatures, humidity, dew point, pressure, visibility, precipitation, 7-day averages, the previous day's values, a few squared and interaction terms, month, day of year, season, today's maximum heat index, and today's heat-risk status.
- **Models:** XGBoost and AdaBoost, each as a regressor (heat index) and a classifier (heat risk). The regressors predict the change in heat index from today to tomorrow, and the forecast is today's value plus that change.
- **Class imbalance:** handled with `scale_pos_weight` (XGBoost) and `class_weight='balanced'` (AdaBoost).
- **Tuning:** grid search with `TimeSeriesSplit` (5 folds), so each fold trains on earlier years and scores on later ones.
- **Warning cutoff:** instead of the default 0.5, each classifier uses the probability cutoff that gave the best F1 on the validation years (about 0.79). That same cutoff is then applied to the test years.

## Repository structure

```
├── xgboost_adaboost_model.py   # full pipeline: targets, training, tuning, evaluation, plots
├── data/processed/             # train, validation and test CSVs
├── models/                     # saved models (.pkl)
└── outputs/                    # predictions (.csv) and charts (.png)
```

## How to run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
python xgboost_adaboost_model.py
```

The script runs from its own folder, and it rebuilds everything in `models/` and `outputs/`. Results repeat exactly from run to run because all random seeds are fixed (`random_state=42`).

## Limitations and next steps

- One day ahead is hard to beat: Forecasting 2–3 days ahead, where "same as today" gets worse, is where the models are most likely to add value.
- The start of a heat spell matters most: The baseline always misses the first hot day of a spell. Scoring those days separately would show whether the models give useful warning.
- Missing a dangerous day is worse than a false alarm: A cutoff tuned for high recall would suit a warning system better than one tuned for F1.
- The hottest days are still slightly under-forecast: On test days above 108 °F, XGBoost is 2.3 °F lower on average and a bit less accurate than the baseline. Austin's hottest days have become more common than in the training years, so training on more recent data could help.
- Daily data only: Without hourly readings, afternoon humidity has to be estimated from the dew point.
