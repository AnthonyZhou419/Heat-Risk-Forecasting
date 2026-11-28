"""XGBoost and AdaBoost models for Austin heat risk prediction.

Trains four models on the train/validation/test splits made by prepare_data.py:
  - XGBoost and AdaBoost regressors that forecast the next day's heat index
  - XGBoost and AdaBoost classifiers that predict heat risk (0/1)

Inputs:  data/processed/{train,validation,test}_data.csv
Outputs: models/*.pkl, outputs/predictions_{val,test}.csv, outputs/*.png

Run:  python prepare_data.py   (once, or to pull newer NOAA data)
      python xgboost_adaboost_model.py
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_curve, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings('ignore')

# Run from this script's folder so the relative data/, models/ and outputs/ paths work
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print(f"XGBoost version: {xgb.__version__}")

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


# ---------------------------------------------------------------------------
# Heat index functions
# ---------------------------------------------------------------------------

def rh_from_dewpoint(temp_f, dewpoint_f):
    """Relative humidity (%) at a given temperature, from the dew point (Magnus formula).

    The data only has daily AVERAGE humidity, which is mostly set by the cool morning.
    The dew point changes much less during the day, so it gives a better estimate of
    the humidity at the time of the daily high.
    """
    temp_c = (temp_f - 32) * 5 / 9
    dew_c = (dewpoint_f - 32) * 5 / 9
    rh = 100 * np.exp(17.625 * dew_c / (243.04 + dew_c)) / np.exp(17.625 * temp_c / (243.04 + temp_c))
    return np.clip(rh, 0, 100)


def heat_index(temp_f, rh):
    """Heat index (°F) using the National Weather Service method.

    https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml
    """
    # Simple formula, used for milder conditions
    simple = 0.5 * (temp_f + 61.0 + (temp_f - 68.0) * 1.2 + rh * 0.094)

    # Full Rothfusz regression, used when it's hot
    full = (-42.379 + 2.04901523 * temp_f + 10.14333127 * rh
            - 0.22475541 * temp_f * rh - 6.83783e-3 * temp_f ** 2 - 5.481717e-2 * rh ** 2
            + 1.22874e-3 * temp_f ** 2 * rh + 8.5282e-4 * temp_f * rh ** 2
            - 1.99e-6 * temp_f ** 2 * rh ** 2)

    # NWS adjustments for very dry and very humid conditions
    dry = (rh < 13) & (temp_f >= 80) & (temp_f <= 112)
    full = np.where(dry, full - ((13 - rh) / 4) * np.sqrt(np.clip(17 - np.abs(temp_f - 95), 0, None) / 17), full)
    humid = (rh > 85) & (temp_f >= 80) & (temp_f <= 87)
    full = np.where(humid, full + ((rh - 85) / 10) * ((87 - temp_f) / 5), full)

    # Use the full formula once the simple estimate (averaged with the temperature) reaches 80°F
    return np.where((simple + temp_f) / 2 >= 80, full, simple)


def best_threshold(y_true, prob):
    """Probability cutoff that gives the highest F1 score on the given data.

    precision_recall_curve tries every possible cutoff and returns the precision and
    recall at each one; F1 combines the two.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    # The last precision/recall pair has no matching cutoff, so leave it out
    return thresholds[np.argmax(f1[:-1])]


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

train_data = pd.read_csv('data/processed/train_data.csv')
val_data = pd.read_csv('data/processed/validation_data.csv')
test_data = pd.read_csv('data/processed/test_data.csv')

print(f"Train shape: {train_data.shape}")
print(f"Validation shape: {val_data.shape}")
print(f"Test shape: {test_data.shape}")
print(f"\nColumns: {train_data.columns.tolist()}")

# ---------------------------------------------------------------------------
# Heat-risk target: forecast whether TOMORROW is a heat-risk day
# ---------------------------------------------------------------------------

# Hot day cutoff: 95th percentile of daily highs, only from training data 

heat_cutoff = train_data["TempHighF"].quantile(.95)

# Stack the three sets in order by date so streaks can cross split boundaries 
train_data["split"] = "train"
val_data["split"] = "val"
test_data["split"] = "test"
all_data = pd.concat([train_data,val_data,test_data],ignore_index=True)

# Daily max heat index: the daily high + the humidity at that temperature
all_data["rh_at_high"] = rh_from_dewpoint(all_data["TempHighF"], all_data["DewPointAvgF"])
all_data["heat_index_max"] = heat_index(all_data["TempHighF"], all_data["rh_at_high"])

# Heat risk day: dangerous heat index (>= 105°F) OR an unusually hot day for Austin
all_data["heat_risk_day"] = ((all_data["heat_index_max"] >= 105) |
                             (all_data["TempHighF"] >= heat_cutoff)).astype(int)
# Target: is tomorrow a heat risk day? Last day has no tomorrow, so it's dropped later
all_data["heat_risk_tomorrow"] = all_data["heat_risk_day"].shift(-1, fill_value=0)
# Regression target: tomorrow's daily max heat index (same heat index as the classifier).
# The last day has no tomorrow, so it's missing and gets dropped later
all_data["heat_index_tomorrow"] = all_data["heat_index_max"].shift(-1)

# Split back into three parts 
train_data = all_data[all_data['split'] == 'train'].copy()
val_data = all_data[all_data['split'] == 'val'].copy()
test_data = all_data[all_data['split'] == 'test'].copy()


# ---------------------------------------------------------------------------
# Features and targets
# ---------------------------------------------------------------------------

print("=" * 80)
print("FEATURE PREPARATION AND SELECTION")
print("=" * 80)

feature_cols = [
    # Temperature
    'TempHighF', 'TempLowF', 'TempAvgF',
    'DailyTempRange', 'TempAvg_7day', 'PrevDayTemp',

    # Humidity and dew point
    'HumidityAvgPercent', 'DewPointAvgF',
    'HumidityAvg_7day', 'PrevDayHumidity',

    # Atmospheric/weather conditions
    'sealevelpressure', 'VisibilityAvgMiles', 'PrecipitationSumInches',

    # Engineered nonlinear features
    'TempAvgF_squared',
    'HumidityAvgPercent_squared',
    'Pressure_squared',
    'TempPressure',

    # Time-based features
    'Month', 'DayOfYear', 'Season_Encoded',

    # Today's heat index and heat risk status (both known by the end of today)
    'heat_index_max', 'heat_risk_day',
]

# Keep only the features that exist in the data
available_features = [col for col in feature_cols if col in train_data.columns]
missing_features = [col for col in feature_cols if col not in train_data.columns]

if missing_features:
    print(f"WARNING: Missing features: {missing_features}")
    feature_cols = available_features

print(f"\nSelected {len(feature_cols)} features")
print(f"Features: {feature_cols}")

# Label-encode categorical columns
categorical_cols = ['Season']
existing_categorical = [col for col in categorical_cols if col in train_data.columns]

if existing_categorical:
    print(f"\nEncoding categorical variables: {existing_categorical}")
    label_encoders = {}

    for col in existing_categorical:
        le = LabelEncoder()
        train_data[f'{col}_encoded'] = le.fit_transform(train_data[col].astype(str))
        val_data[f'{col}_encoded'] = le.transform(val_data[col].astype(str))
        test_data[f'{col}_encoded'] = le.transform(test_data[col].astype(str))
        label_encoders[col] = le

    feature_cols.extend([f'{col}_encoded' for col in existing_categorical])
    feature_cols = [col for col in feature_cols if col not in categorical_cols]
    print("Categorical variables encoded")

X_train = train_data[feature_cols].copy()
X_val = val_data[feature_cols].copy()
X_test = test_data[feature_cols].copy()

# Regression targets
y_train_reg = train_data['heat_index_tomorrow'].copy()
y_val_reg = val_data['heat_index_tomorrow'].copy()
y_test_reg = test_data['heat_index_tomorrow'].copy()

# Classification targets
y_train_cls = train_data['heat_risk_tomorrow'].copy()
y_val_cls = val_data['heat_risk_tomorrow'].copy()
y_test_cls = test_data['heat_risk_tomorrow'].copy()

# Drop rows where the regression target is missing
train_mask = ~y_train_reg.isnull()
val_mask = ~y_val_reg.isnull()
test_mask = ~y_test_reg.isnull()

X_train = X_train[train_mask].copy()
y_train_reg = y_train_reg[train_mask].copy()
y_train_cls = y_train_cls[train_mask].copy()

X_val = X_val[val_mask].copy()
y_val_reg = y_val_reg[val_mask].copy()
y_val_cls = y_val_cls[val_mask].copy()

X_test = X_test[test_mask].copy()
y_test_reg = y_test_reg[test_mask].copy()
y_test_cls = y_test_cls[test_mask].copy()

print(f"\nFinal feature shape: {X_train.shape}")
print(f"Regression target - Mean: {y_train_reg.mean():.2f}°F, Std: {y_train_reg.std():.2f}°F")

# The regressors learn the CHANGE in heat index from today to tomorrow; the forecast is
# today's heat index plus that change. Tree models can't predict beyond the values they were
# trained on, so predicting the raw heat index left them stuck below the hottest days, which
# became much more common after the training years.
y_train_reg_change = y_train_reg - X_train['heat_index_max']
print(f"Classification target - Class 1: {(y_train_cls == 1).mean()*100:.2f}%")


# ---------------------------------------------------------------------------
# XGBoost regressor
# ---------------------------------------------------------------------------

print("=" * 80)
print("BUILDING XGBOOST REGRESSOR")
print("=" * 80)

xgb_n_estimators = 400      # number of trees
xgb_max_depth = 8           # max depth of each tree
xgb_learning_rate = 0.05    # eta
xgb_subsample = 1
xgb_colsample_bytree = 1

xgb_regressor = xgb.XGBRegressor(
    random_state=42,
    n_jobs=-1,
    verbosity=0,
    n_estimators=xgb_n_estimators,
    max_depth=xgb_max_depth,
    learning_rate=xgb_learning_rate,
    subsample=xgb_subsample,
    colsample_bytree=xgb_colsample_bytree,
)
xgb_regressor.fit(X_train, y_train_reg_change)

y_train_pred_xgb_reg = X_train['heat_index_max'].values + xgb_regressor.predict(X_train)
y_val_pred_xgb_reg = X_val['heat_index_max'].values + xgb_regressor.predict(X_val)
y_test_pred_xgb_reg = X_test['heat_index_max'].values + xgb_regressor.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train_reg, y_train_pred_xgb_reg))
val_rmse = np.sqrt(mean_squared_error(y_val_reg, y_val_pred_xgb_reg))
test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_test_pred_xgb_reg))

train_r2 = r2_score(y_train_reg, y_train_pred_xgb_reg)
val_r2 = r2_score(y_val_reg, y_val_pred_xgb_reg)
test_r2 = r2_score(y_test_reg, y_test_pred_xgb_reg)

train_mae = mean_absolute_error(y_train_reg, y_train_pred_xgb_reg)
val_mae = mean_absolute_error(y_val_reg, y_val_pred_xgb_reg)
test_mae = mean_absolute_error(y_test_reg, y_test_pred_xgb_reg)

print("\nMean Absolute Error (MAE):")
print(f"Train - MAE: {train_mae:.2f}°F")
print(f"Val   - MAE: {val_mae:.2f}°F")
print(f"Test  - MAE: {test_mae:.2f}°F")

print("\n" + "=" * 80)
print("XGBOOST REGRESSION PERFORMANCE")
print("=" * 80)
print(f"Train - RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
print(f"Val   - RMSE: {val_rmse:.2f}, R²: {val_r2:.4f}")
print(f"Test  - RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")


# ---------------------------------------------------------------------------
# XGBoost classifier
# ---------------------------------------------------------------------------

print("=" * 80)
print("BUILDING XGBOOST CLASSIFIER")
print("=" * 80)

# Class balance (heat-risk days are rare, so weight the positive class)
class_counts = y_train_cls.value_counts().sort_index()
neg_count = class_counts.get(0, 0)
pos_count = class_counts.get(1, 0)

print("Class distribution (train):")
print(f"  Class 0 (no heat risk): {neg_count}")
print(f"  Class 1 (heat risk):    {pos_count}")

if pos_count == 0:
    xgb_scale_pos_weight = 1.0
    print("Warning: No positive samples in training data. scale_pos_weight set to 1.0")
else:
    xgb_scale_pos_weight = neg_count / pos_count

print(f"scale_pos_weight (neg/pos): {xgb_scale_pos_weight:.2f}")

# Same tree settings as the regressor
xgb_cls_n_estimators = xgb_n_estimators
xgb_cls_max_depth = xgb_max_depth
xgb_cls_learning_rate = xgb_learning_rate
xgb_cls_subsample = xgb_subsample
xgb_cls_colsample_bytree = xgb_colsample_bytree

xgb_classifier = xgb.XGBClassifier(
    random_state=42,
    n_jobs=-1,
    verbosity=0,
    objective="binary:logistic",
    n_estimators=xgb_cls_n_estimators,
    max_depth=xgb_cls_max_depth,
    learning_rate=xgb_cls_learning_rate,
    subsample=xgb_cls_subsample,
    colsample_bytree=xgb_cls_colsample_bytree,
    scale_pos_weight=xgb_scale_pos_weight,
    eval_metric="logloss",
)
xgb_classifier.fit(X_train, y_train_cls)

y_train_pred_xgb_cls = xgb_classifier.predict(X_train)
y_val_pred_xgb_cls = xgb_classifier.predict(X_val)
y_test_pred_xgb_cls = xgb_classifier.predict(X_test)

train_acc = accuracy_score(y_train_cls, y_train_pred_xgb_cls)
val_acc = accuracy_score(y_val_cls, y_val_pred_xgb_cls)
test_acc = accuracy_score(y_test_cls, y_test_pred_xgb_cls)

train_f1 = f1_score(y_train_cls, y_train_pred_xgb_cls, zero_division=0)
val_f1 = f1_score(y_val_cls, y_val_pred_xgb_cls, zero_division=0)
test_f1 = f1_score(y_test_cls, y_test_pred_xgb_cls, zero_division=0)

print("\n" + "=" * 80)
print("XGBOOST CLASSIFICATION PERFORMANCE")
print("=" * 80)
print(f"Train - Accuracy: {train_acc:.4f}, F1: {train_f1:.4f}")
print(f"Val   - Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")
print(f"Test  - Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}")


# ---------------------------------------------------------------------------
# AdaBoost regressor
# ---------------------------------------------------------------------------

print("=" * 80)
print("BUILDING ADABOOST REGRESSOR")
print("=" * 80)

# AdaBoost can't handle missing values, so fill them with the training median
imputer = SimpleImputer(strategy="median")

X_train_ada = imputer.fit_transform(X_train)
X_val_ada = imputer.transform(X_val)
X_test_ada = imputer.transform(X_test)

ada_n_estimators = 50
ada_learning_rate = 0.05
base_max_depth = 5          # depth of each base decision tree

ada_regressor = AdaBoostRegressor(
    estimator=DecisionTreeRegressor(max_depth=base_max_depth, random_state=42),
    n_estimators=ada_n_estimators,
    learning_rate=ada_learning_rate,
    random_state=42,
)
ada_regressor.fit(X_train_ada, y_train_reg_change)

y_train_pred_ada_reg = X_train['heat_index_max'].values + ada_regressor.predict(X_train_ada)
y_val_pred_ada_reg = X_val['heat_index_max'].values + ada_regressor.predict(X_val_ada)
y_test_pred_ada_reg = X_test['heat_index_max'].values + ada_regressor.predict(X_test_ada)

train_rmse = np.sqrt(mean_squared_error(y_train_reg, y_train_pred_ada_reg))
val_rmse = np.sqrt(mean_squared_error(y_val_reg, y_val_pred_ada_reg))
test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_test_pred_ada_reg))

train_r2 = r2_score(y_train_reg, y_train_pred_ada_reg)
val_r2 = r2_score(y_val_reg, y_val_pred_ada_reg)
test_r2 = r2_score(y_test_reg, y_test_pred_ada_reg)

print("\n" + "=" * 80)
print("ADABOOST REGRESSION PERFORMANCE")
print("=" * 80)
print(f"Train - RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
print(f"Val   - RMSE: {val_rmse:.2f}, R²: {val_r2:.4f}")
print(f"Test  - RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")


# ---------------------------------------------------------------------------
# AdaBoost classifier
# ---------------------------------------------------------------------------

print("=" * 80)
print("BUILDING ADABOOST CLASSIFIER")
print("=" * 80)

base_cls_max_depth = 3

imputer_cls = SimpleImputer(strategy="median")

X_train_ada_cls = imputer_cls.fit_transform(X_train)
X_val_ada_cls = imputer_cls.transform(X_val)
X_test_ada_cls = imputer_cls.transform(X_test)

ada_classifier = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=base_cls_max_depth, random_state=42,
                                     class_weight='balanced'),
    n_estimators=ada_n_estimators,
    learning_rate=ada_learning_rate,
    random_state=42,
)
ada_classifier.fit(X_train_ada_cls, y_train_cls)

y_train_pred_ada_cls = ada_classifier.predict(X_train_ada_cls)
y_val_pred_ada_cls = ada_classifier.predict(X_val_ada_cls)
y_test_pred_ada_cls = ada_classifier.predict(X_test_ada_cls)

train_acc = accuracy_score(y_train_cls, y_train_pred_ada_cls)
val_acc = accuracy_score(y_val_cls, y_val_pred_ada_cls)
test_acc = accuracy_score(y_test_cls, y_test_pred_ada_cls)

train_f1 = f1_score(y_train_cls, y_train_pred_ada_cls, zero_division=0)
val_f1 = f1_score(y_val_cls, y_val_pred_ada_cls, zero_division=0)
test_f1 = f1_score(y_test_cls, y_test_pred_ada_cls, zero_division=0)

print("\n" + "=" * 80)
print("ADABOOST CLASSIFICATION PERFORMANCE")
print("=" * 80)
print(f"Train - Accuracy: {train_acc:.4f}, F1: {train_f1:.4f}")
print(f"Val   - Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")
print(f"Test  - Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}")


# ---------------------------------------------------------------------------
# Hyperparameter tuning (set perform_tuning = False to skip it)
#
# TimeSeriesSplit keeps time order: each round trains on earlier years and
# scores on the years right after, so no future data is used to pick settings.
# ---------------------------------------------------------------------------

perform_tuning = True

class_counts = y_train_cls.value_counts().sort_index()
neg_count = class_counts.get(0, 0)
pos_count = class_counts.get(1, 0)

if pos_count == 0:
    pos_weight = 1.0
    print("Warning: No positive samples in training data. Using pos_weight = 1.0")
else:
    pos_weight = neg_count / pos_count

if perform_tuning:
    print("=" * 80)
    print("HYPERPARAMETER TUNING")
    print("=" * 80)

    param_grid_xgb_reg = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 1.0],
    }

    print("\nTuning XGBoost Regression Model...")
    grid_search_xgb_reg = GridSearchCV(
        estimator=xgb.XGBRegressor(random_state=42, n_jobs=-1),
        param_grid=param_grid_xgb_reg,
        cv=TimeSeriesSplit(n_splits=5),
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1,
    )
    grid_search_xgb_reg.fit(X_train, y_train_reg_change)
    print(f"Best parameters: {grid_search_xgb_reg.best_params_}")
    xgb_regressor = grid_search_xgb_reg.best_estimator_

    param_grid_xgb_cls = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6],
        'learning_rate': [0.01, 0.1],
        'scale_pos_weight': [pos_weight, pos_weight * 1.5],
    }

    print("\nTuning XGBoost Classification Model...")
    grid_search_xgb_cls = GridSearchCV(
        estimator=xgb.XGBClassifier(random_state=42, n_jobs=-1),
        param_grid=param_grid_xgb_cls,
        cv=TimeSeriesSplit(n_splits=5),
        scoring='f1',
        n_jobs=-1,
        verbose=1,
    )
    grid_search_xgb_cls.fit(X_train, y_train_cls)
    print(f"Best parameters: {grid_search_xgb_cls.best_params_}")
    xgb_classifier = grid_search_xgb_cls.best_estimator_

    param_grid_ada_reg = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1, 0.5, 1.0],
        'estimator__max_depth': [3, 5, 8],   # depth of each base decision tree
    }

    print("\nTuning AdaBoost Regression Model...")
    grid_search_ada_reg = GridSearchCV(
        estimator=AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3, random_state=42),
                                    random_state=42),
        param_grid=param_grid_ada_reg,
        cv=TimeSeriesSplit(n_splits=5),
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1,
    )
    grid_search_ada_reg.fit(X_train_ada, y_train_reg_change)
    print(f"Best parameters: {grid_search_ada_reg.best_params_}")
    ada_regressor = grid_search_ada_reg.best_estimator_

    print("\nHyperparameter tuning complete!")
else:
    print("=" * 80)
    print("SKIPPING HYPERPARAMETER TUNING")
    print("=" * 80)
    print("Set perform_tuning = True to enable hyperparameter tuning")
    print("Using initial models with default hyperparameters")


# ---------------------------------------------------------------------------
# Compare models on the test set
# ---------------------------------------------------------------------------

print("=" * 80)
print("COMPREHENSIVE MODEL EVALUATION AND COMPARISON")
print("=" * 80)

# Predictions from the final models (they change if tuning ran)
y_train_pred_xgb_reg = X_train['heat_index_max'].values + xgb_regressor.predict(X_train)
y_val_pred_xgb_reg = X_val['heat_index_max'].values + xgb_regressor.predict(X_val)
y_test_pred_xgb_reg = X_test['heat_index_max'].values + xgb_regressor.predict(X_test)

y_train_pred_ada_reg = X_train['heat_index_max'].values + ada_regressor.predict(X_train_ada)
y_val_pred_ada_reg = X_val['heat_index_max'].values + ada_regressor.predict(X_val_ada)
y_test_pred_ada_reg = X_test['heat_index_max'].values + ada_regressor.predict(X_test_ada)

y_train_pred_xgb_cls = xgb_classifier.predict(X_train)
y_val_pred_xgb_cls = xgb_classifier.predict(X_val)
y_test_pred_xgb_cls = xgb_classifier.predict(X_test)

y_train_pred_ada_cls = ada_classifier.predict(X_train_ada_cls)
y_val_pred_ada_cls = ada_classifier.predict(X_val_ada_cls)
y_test_pred_ada_cls = ada_classifier.predict(X_test_ada_cls)

# Warning cutoffs: instead of the default 0.5, pick the probability cutoff with the
# best F1 on the VALIDATION set, then apply that same cutoff to the test set
xgb_val_proba = xgb_classifier.predict_proba(X_val)[:, 1]
ada_val_proba = ada_classifier.predict_proba(X_val_ada_cls)[:, 1]
xgb_cutoff = best_threshold(y_val_cls, xgb_val_proba)
ada_cutoff = best_threshold(y_val_cls, ada_val_proba)
print(f"\nWarning cutoffs chosen on validation set: XGBoost {xgb_cutoff:.3f}, AdaBoost {ada_cutoff:.3f}")

y_val_pred_xgb_cls = (xgb_val_proba >= xgb_cutoff).astype(int)
y_test_pred_xgb_cls = (xgb_classifier.predict_proba(X_test)[:, 1] >= xgb_cutoff).astype(int)
y_val_pred_ada_cls = (ada_val_proba >= ada_cutoff).astype(int)
y_test_pred_ada_cls = (ada_classifier.predict_proba(X_test_ada_cls)[:, 1] >= ada_cutoff).astype(int)

# Regression
print("\n" + "=" * 80)
print("REGRESSION COMPARISON (Test Set)")
print("=" * 80)

xgb_test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_test_pred_xgb_reg))
ada_test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_test_pred_ada_reg))

xgb_test_mae = mean_absolute_error(y_test_reg, y_test_pred_xgb_reg)
ada_test_mae = mean_absolute_error(y_test_reg, y_test_pred_ada_reg)

xgb_test_r2 = r2_score(y_test_reg, y_test_pred_xgb_reg)
ada_test_r2 = r2_score(y_test_reg, y_test_pred_ada_reg)

# Baseline: tomorrow's heat index = today's
baseline_reg_pred = test_data.loc[y_test_reg.index, 'heat_index_max']
base_test_rmse = np.sqrt(mean_squared_error(y_test_reg, baseline_reg_pred))
base_test_mae = mean_absolute_error(y_test_reg, baseline_reg_pred)
base_test_r2 = r2_score(y_test_reg, baseline_reg_pred)

comparison_reg = pd.DataFrame({
    'Model': ['Baseline (tomorrow = today)', 'XGBoost', 'AdaBoost'],
    'RMSE': [base_test_rmse, xgb_test_rmse, ada_test_rmse],
    'MAE': [base_test_mae, xgb_test_mae, ada_test_mae],
    'R²': [base_test_r2, xgb_test_r2, ada_test_r2],
})
print(comparison_reg.to_string(index=False))

# Classification
print("\n" + "=" * 80)
print("CLASSIFICATION COMPARISON (Test Set)")
print("=" * 80)

xgb_test_acc = accuracy_score(y_test_cls, y_test_pred_xgb_cls)
xgb_test_f1 = f1_score(y_test_cls, y_test_pred_xgb_cls, zero_division=0)
xgb_test_prec = precision_score(y_test_cls, y_test_pred_xgb_cls, zero_division=0)
xgb_test_recall = recall_score(y_test_cls, y_test_pred_xgb_cls, zero_division=0)

ada_test_acc = accuracy_score(y_test_cls, y_test_pred_ada_cls)
ada_test_f1 = f1_score(y_test_cls, y_test_pred_ada_cls, zero_division=0)
ada_test_prec = precision_score(y_test_cls, y_test_pred_ada_cls, zero_division=0)
ada_test_recall = recall_score(y_test_cls, y_test_pred_ada_cls, zero_division=0)

# Baseline: tomorrow's heat risk status = today's
baseline_pred = test_data.loc[y_test_cls.index, 'heat_risk_day']
base_test_acc = accuracy_score(y_test_cls, baseline_pred)
base_test_prec = precision_score(y_test_cls, baseline_pred, zero_division=0)
base_test_recall = recall_score(y_test_cls, baseline_pred, zero_division=0)
base_test_f1 = f1_score(y_test_cls, baseline_pred, zero_division=0)

comparison_cls = pd.DataFrame({
    'Model': ['Baseline (tomorrow = today)', 'XGBoost', 'AdaBoost'],
    'Accuracy': [base_test_acc, xgb_test_acc, ada_test_acc],
    'Precision': [base_test_prec, xgb_test_prec, ada_test_prec],
    'Recall': [base_test_recall, xgb_test_recall, ada_test_recall],
    'F1-Score': [base_test_f1, xgb_test_f1, ada_test_f1],
})
print(comparison_cls.to_string(index=False))


# ---------------------------------------------------------------------------
# Comparison charts
# ---------------------------------------------------------------------------

print("\n" + "=" * 80)
print("VISUALIZATIONS")
print("=" * 80)

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# Test period for chart titles, e.g. "Nov 2022 – Nov 2026"
test_dates = pd.to_datetime(test_data.loc[y_test_reg.index, 'Date'])
test_period = f"{test_dates.min():%b %Y} – {test_dates.max():%b %Y}"

# 1. Predicted vs. actual heat index: one panel per model, so the points don't overlap
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
lims = [min(y_test_reg.min(), y_test_pred_xgb_reg.min(), y_test_pred_ada_reg.min()) - 2,
        max(y_test_reg.max(), y_test_pred_xgb_reg.max(), y_test_pred_ada_reg.max()) + 2]

for ax, name, pred, rmse, mae, color in [
        (axes[0], 'XGBoost', y_test_pred_xgb_reg, xgb_test_rmse, xgb_test_mae, 'tab:blue'),
        (axes[1], 'AdaBoost', y_test_pred_ada_reg, ada_test_rmse, ada_test_mae, 'tab:orange')]:
    ax.scatter(y_test_reg, pred, alpha=0.35, s=12, color=color)
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect forecast')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f'{name}  (RMSE {rmse:.2f}°F, MAE {mae:.2f}°F)')
    ax.set_xlabel("Actual heat index tomorrow (°F)")
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Predicted heat index tomorrow (°F)")

fig.suptitle(f'Heat Index Forecast vs. Actual, Test Period {test_period}', fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/regression_predicted_vs_actual.png', dpi=150, bbox_inches='tight')
plt.show()

# 2. The most recent complete summer, day by day: actual vs. XGBoost vs. the
#    "tomorrow = today" baseline. Each row's forecast is for the NEXT day, so plot it on
#    that day's date
forecast_dates = test_dates + pd.Timedelta(days=1)
last = forecast_dates.max()
summer_year = last.year if last >= pd.Timestamp(f"{last.year}-09-30") else last.year - 1
summer = ((forecast_dates >= f'{summer_year}-06-01') & (forecast_dates <= f'{summer_year}-09-30')).values

plt.figure(figsize=(13, 5))
plt.plot(forecast_dates[summer], y_test_reg.values[summer], color='black', linewidth=2, label='Actual')
plt.plot(forecast_dates[summer], y_test_pred_xgb_reg[summer], color='tab:blue', label='XGBoost forecast')
plt.plot(forecast_dates[summer], baseline_reg_pred.values[summer], color='gray', linestyle='--',
         label='Baseline (tomorrow = today)')
plt.axhline(105, color='tab:red', linestyle=':', linewidth=1.5, label='NWS danger level (105°F)')
plt.title(f'Summer {summer_year}: Daily Max Heat Index, Actual vs. Forecast', fontweight='bold')
plt.ylabel('Heat index (°F)')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/summer_forecast.png', dpi=150, bbox_inches='tight')
plt.show()

# 3. Confusion matrices: baseline next to both models, on the same color scale
labels = ['No heat risk', 'Heat risk']
matrices = [('Baseline (tomorrow = today)', confusion_matrix(y_test_cls, baseline_pred)),
            ('XGBoost', confusion_matrix(y_test_cls, y_test_pred_xgb_cls)),
            ('AdaBoost', confusion_matrix(y_test_cls, y_test_pred_ada_cls))]
vmax = max(cm.max() for _, cm in matrices)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, cm) in zip(axes, matrices):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', vmin=0, vmax=vmax, cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={'size': 13})
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
fig.suptitle(f'Heat-Risk Tomorrow: Confusion Matrices, Test Period {test_period}', fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

# 4. Warning cutoff tradeoff (XGBoost): lowering the cutoff catches more heat-risk days
#    but produces more false positives
xgb_test_proba = xgb_classifier.predict_proba(X_test)[:, 1]
cutoffs = np.linspace(0.05, 0.95, 91)
caught = [((xgb_test_proba >= c) & (y_test_cls.values == 1)).sum() for c in cutoffs]
false_positives = [((xgb_test_proba >= c) & (y_test_cls.values == 0)).sum() for c in cutoffs]

plt.figure(figsize=(10, 5.5))
plt.plot(cutoffs, caught, color='tab:blue', linewidth=2, label='Heat-risk days caught')
plt.plot(cutoffs, false_positives, color='tab:red', linewidth=2, label='False positives')
plt.axhline(y_test_cls.sum(), color='tab:blue', linestyle=':', linewidth=1,
            label=f'All heat-risk days ({int(y_test_cls.sum())})')
plt.axvline(xgb_cutoff, color='black', linestyle='--', linewidth=1,
            label=f'Cutoff chosen on validation ({xgb_cutoff:.2f})')
plt.title('XGBoost Warning Cutoff: Caught Days vs. False Positives (Test)', fontweight='bold')
plt.xlabel('Probability cutoff for issuing a heat-risk warning')
plt.ylabel('Number of days')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/warning_cutoff_tradeoff.png', dpi=150, bbox_inches='tight')
plt.show()

print("Charts saved to 'outputs/'")

# ---------------------------------------------------------------------------
# Heat map: heat-risk days per month, every year
# ---------------------------------------------------------------------------

dates = pd.to_datetime(all_data["Date"])

# Count heat-risk days for each (year, month), then turn months into columns
risk_days = (all_data["heat_risk_day"]
             .groupby([dates.dt.year.rename("Year"), dates.dt.month.rename("Month")])
             .sum()
             .unstack(fill_value=0)
             .reindex(columns=range(1, 13), fill_value=0))
risk_days.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Keep only the months that ever had a heat-risk day (in this data, May–September)
risk_days = risk_days.loc[:, risk_days.sum() > 0]

plt.figure(figsize=(7, 9))
sns.heatmap(risk_days, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, cbar_kws={"label": "Heat-risk days"})
plt.title(f"Austin Heat-Risk Days by Month, {dates.min().year}–{dates.max().year}", fontweight="bold")
plt.xlabel("")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/heat_risk_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("Heat map saved to 'outputs/heat_risk_heatmap.png'")
# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

print("=" * 80)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

xgb_reg_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_regressor.feature_importances_,
}).sort_values('importance', ascending=False)

xgb_cls_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_classifier.feature_importances_,
}).sort_values('importance', ascending=False)

ada_reg_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': ada_regressor.feature_importances_,
}).sort_values('importance', ascending=False)

ada_cls_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': ada_classifier.feature_importances_,
}).sort_values('importance', ascending=False)

print("\nTop 10 Features - XGBoost Regression:")
print(xgb_reg_importance.head(10).to_string(index=False))

print("\nTop 10 Features - XGBoost Classification:")
print(xgb_cls_importance.head(10).to_string(index=False))

print("\nTop 10 Features - AdaBoost Regression:")
print(ada_reg_importance.head(10).to_string(index=False))

print("\nTop 10 Features - AdaBoost Classification:")
print(ada_cls_importance.head(10).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Importance Comparison', fontsize=14, fontweight='bold')

top_n = 15

axes[0, 0].barh(xgb_reg_importance.head(top_n)['feature'],
                xgb_reg_importance.head(top_n)['importance'], color='steelblue')
axes[0, 0].invert_yaxis()
axes[0, 0].set_title('XGBoost Regression (change in heat index)')
axes[0, 0].grid(alpha=0.3)

axes[0, 1].barh(xgb_cls_importance.head(top_n)['feature'],
                xgb_cls_importance.head(top_n)['importance'], color='darkgreen')
axes[0, 1].invert_yaxis()
axes[0, 1].set_title('XGBoost Classification (heat risk tomorrow)')
axes[0, 1].grid(alpha=0.3)

axes[1, 0].barh(ada_reg_importance.head(top_n)['feature'],
                ada_reg_importance.head(top_n)['importance'], color='darkorange')
axes[1, 0].invert_yaxis()
axes[1, 0].set_title('AdaBoost Regression (change in heat index)')
axes[1, 0].grid(alpha=0.3)

axes[1, 1].barh(ada_cls_importance.head(top_n)['feature'],
                ada_cls_importance.head(top_n)['importance'], color='firebrick')
axes[1, 1].invert_yaxis()
axes[1, 1].set_title('AdaBoost Classification (heat risk tomorrow)')
axes[1, 1].grid(alpha=0.3)

for ax in axes.flat:
    ax.set_xlabel('Importance (share of total)')

plt.tight_layout()
plt.savefig('outputs/feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nFeature importance plots saved")


# ---------------------------------------------------------------------------
# Save models and predictions
# ---------------------------------------------------------------------------

print("=" * 80)
print("SAVING MODELS AND PREDICTIONS")
print("=" * 80)

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

joblib.dump(xgb_regressor, 'models/xgb_regression.pkl')
joblib.dump(xgb_classifier, 'models/xgb_classification.pkl')
joblib.dump(ada_regressor, 'models/ada_regression.pkl')
joblib.dump(ada_classifier, 'models/ada_classification.pkl')

# Probability of heat risk (class 1)
y_val_pred_xgb_cls_proba = xgb_classifier.predict_proba(X_val)[:, 1]
y_test_pred_xgb_cls_proba = xgb_classifier.predict_proba(X_test)[:, 1]

y_val_pred_ada_cls_proba = ada_classifier.predict_proba(X_val_ada_cls)[:, 1]
y_test_pred_ada_cls_proba = ada_classifier.predict_proba(X_test_ada_cls)[:, 1]

# Dates for the rows kept after dropping missing targets
val_dates = val_data.loc[y_val_reg.index, 'Date'].reset_index(drop=True)
test_dates = test_data.loc[y_test_reg.index, 'Date'].reset_index(drop=True)

predictions_val = pd.DataFrame({
    'Date': val_dates,
    'actual_heat_index': y_val_reg.values,
    'predicted_heat_index_xgb': y_val_pred_xgb_reg,
    'predicted_heat_index_ada': y_val_pred_ada_reg,
    'actual_heat_risk': y_val_cls.values,
    'predicted_heat_risk_xgb': y_val_pred_xgb_cls,
    'predicted_heat_risk_ada': y_val_pred_ada_cls,
    'predicted_heat_risk_xgb_proba': y_val_pred_xgb_cls_proba,
    'predicted_heat_risk_ada_proba': y_val_pred_ada_cls_proba,
})

predictions_test = pd.DataFrame({
    'Date': test_dates,
    'actual_heat_index': y_test_reg.values,
    'predicted_heat_index_xgb': y_test_pred_xgb_reg,
    'predicted_heat_index_ada': y_test_pred_ada_reg,
    'actual_heat_risk': y_test_cls.values,
    'predicted_heat_risk_xgb': y_test_pred_xgb_cls,
    'predicted_heat_risk_ada': y_test_pred_ada_cls,
    'predicted_heat_risk_xgb_proba': y_test_pred_xgb_cls_proba,
    'predicted_heat_risk_ada_proba': y_test_pred_ada_cls_proba,
})

predictions_val.to_csv('outputs/predictions_val.csv', index=False)
predictions_test.to_csv('outputs/predictions_test.csv', index=False)

# Check that every file was written
for file in ['xgb_regression.pkl', 'xgb_classification.pkl',
             'ada_regression.pkl', 'ada_classification.pkl',
             'predictions_val.csv', 'predictions_test.csv']:
    path = f"{'models' if file.endswith('.pkl') else 'outputs'}/{file}"
    if os.path.exists(path):
        print(f"  {file} exists")
    else:
        print(f"  {file} not found!")
