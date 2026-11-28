"""Download NOAA weather data for Austin and build the train/validation/test files.

Station: Austin Camp Mabry, Austin's official climate station (GHCN ID USW00013958).

Sources (both free from NOAA's National Centers for Environmental Information):
  - GHCN-Daily: official daily high, low and precipitation
    https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily
  - GHCNh (hourly): temperature, dew point, humidity, sea-level pressure and visibility,
    averaged into daily values
    https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly

The daily columns and engineered features follow the SHADE club's original preprocessing,
so xgboost_adaboost_model.py runs on the output unchanged.

Outputs:
  data/raw/ghcn_daily_USW00013958.csv      daily records as downloaded
  data/raw/austin_daily_weather.csv        one cleaned row per day
  data/processed/{train,validation,test}_data.csv

  data/raw/ghcnh/hourly_YYYY.csv           hourly averages, one file per year

Run:  python prepare_data.py
The first run downloads about 300 MB of hourly files (a few minutes) but keeps only the
small hourly averages, so later runs only re-download the current year.
"""

import os
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

STATION = "USW00013958"
START = "2000-01-01"   # Camp Mabry's hourly record is mostly missing in 1999
DAILY_URL = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries"
             f"&stations={STATION}&startDate={START}&endDate={{end}}"
             "&dataTypes=TMAX,TMIN,PRCP&units=standard&format=csv")
HOURLY_URL = ("https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/"
              "access/by-year/{year}/psv/GHCNh_{station}_{year}.psv")

os.makedirs("data/raw/ghcnh", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)


def download(url, path):
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, path)


# ---------------------------------------------------------------------------
# 1. Daily high, low and precipitation (GHCN-Daily)
# ---------------------------------------------------------------------------

daily_path = f"data/raw/ghcn_daily_{STATION}.csv"
download(DAILY_URL.format(end=date.today().isoformat()), daily_path)

daily = pd.read_csv(daily_path, parse_dates=["DATE"])
daily = daily.rename(columns={"DATE": "Date", "TMAX": "TempHighF", "TMIN": "TempLowF",
                              "PRCP": "PrecipitationSumInches"})
daily = daily[["Date", "TempHighF", "TempLowF", "PrecipitationSumInches"]]
print(f"Daily records: {daily['Date'].min().date()} to {daily['Date'].max().date()}")


# ---------------------------------------------------------------------------
# 2. Hourly observations (GHCNh), averaged into daily values
# ---------------------------------------------------------------------------

HOURLY_COLS = ["DATE", "temperature", "dew_point_temperature", "relative_humidity",
               "sea_level_pressure", "visibility"]
# NOAA quality codes that mean a value passed its checks; anything else is dropped
GOOD_QC = {"0", "1", "4", "5", "9", "A", "C", "I", "M", "P", "R", "U"}


def hourly_means(psv_path):
    """Read one year of GHCNh observations and return one row per local hour."""
    want = HOURLY_COLS + [f"{c}_Quality_Code" for c in HOURLY_COLS[1:]]
    h = pd.read_csv(psv_path, sep="|", usecols=lambda c: c in want, low_memory=False)
    for col in HOURLY_COLS[1:]:
        qc = h[f"{col}_Quality_Code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        h.loc[~(qc.isin(GOOD_QC) | h[f"{col}_Quality_Code"].isna()), col] = np.nan

    # GHCNh times are UTC; NOAA's daily records use local standard time (UTC-6), so match that
    h["hour"] = (pd.to_datetime(h["DATE"]) - pd.Timedelta(hours=6)).dt.floor("h")

    # Convert to the units the club's data used: °F, %, hPa (mb) and miles
    h["temp_f"] = h["temperature"] * 9 / 5 + 32
    h["dew_f"] = h["dew_point_temperature"] * 9 / 5 + 32
    h["rh"] = h["relative_humidity"]
    h["slp"] = h["sea_level_pressure"]
    h["vis_mi"] = h["visibility"] / 1.609344

    # Drop physically impossible readings
    h.loc[~h["temp_f"].between(-10, 120), "temp_f"] = np.nan
    h.loc[~h["dew_f"].between(-40, 90) | (h["dew_f"] > h["temp_f"] + 1), "dew_f"] = np.nan
    h.loc[~h["rh"].between(1, 100), "rh"] = np.nan
    h.loc[~h["slp"].between(950, 1060), "slp"] = np.nan
    h.loc[~h["vis_mi"].between(0, 20), "vis_mi"] = np.nan
    # Near-zero visibility in dry air means a faulty sensor (real fog needs humidity near 100%)
    h.loc[(h["vis_mi"] < 0.25) & (h["rh"] < 90), "vis_mi"] = np.nan

    # Average within each hour, so extra special reports don't get extra weight
    return h.groupby("hour")[["temp_f", "dew_f", "rh", "slp", "vis_mi"]].mean()


# The raw yearly files are large (~10 MB each), so keep only the hourly averages
# (data/raw/ghcnh/hourly_YYYY.csv) and delete the raw file after reading it
hourly_parts = []
for year in range(int(START[:4]), date.today().year + 1):
    cache = f"data/raw/ghcnh/hourly_{year}.csv"
    if not os.path.exists(cache) or year == date.today().year:
        psv = f"data/raw/ghcnh/GHCNh_{STATION}_{year}.psv"
        download(HOURLY_URL.format(year=year, station=STATION), psv)
        hourly_means(psv).round(2).to_csv(cache)
        os.remove(psv)
    hourly_parts.append(pd.read_csv(cache, parse_dates=["hour"]))

# An hour near New Year can appear in two yearly files, so combine those
per_hour = pd.concat(hourly_parts).groupby("hour").mean()
per_hour["Date"] = per_hour.index.normalize()
counts = per_hour.groupby("Date").count()
means = per_hour.groupby("Date").mean()

# Only trust a daily average built from at least 18 of the 24 hours
means = means.where(counts >= 18)
means = means.rename(columns={"temp_f": "TempAvgF", "dew_f": "DewPointAvgF",
                              "rh": "HumidityAvgPercent", "slp": "sealevelpressure",
                              "vis_mi": "VisibilityAvgMiles"}).reset_index()


# ---------------------------------------------------------------------------
# 3. Combine, clean and fill gaps (same approach as the club's preprocessing)
# ---------------------------------------------------------------------------

data = daily.merge(means, on="Date", how="left")
data = data[data["Date"] >= START]

# End on the last day both sources cover
last_hourly_day = means.dropna(subset=["TempAvgF"])["Date"].max()
data = data[data["Date"] <= last_hourly_day].sort_values("Date").reset_index(drop=True)

# One row per calendar day
full_range = pd.DataFrame({"Date": pd.date_range(data["Date"].min(), data["Date"].max())})
data = full_range.merge(data, on="Date", how="left")

print("\nMissing values before filling:")
print(data.isna().sum()[data.isna().sum() > 0].to_string())

# Average temperature: fall back to (high + low) / 2 when the hourly record is too thin
data["TempAvgF"] = data["TempAvgF"].fillna((data["TempHighF"] + data["TempLowF"]) / 2)

# Weather persists from day to day, so fill the remaining gaps with the previous day's value
weather_vars = ["TempHighF", "TempLowF", "TempAvgF", "DewPointAvgF",
                "HumidityAvgPercent", "sealevelpressure", "VisibilityAvgMiles"]
data[weather_vars] = data[weather_vars].ffill().bfill()
data["PrecipitationSumInches"] = data["PrecipitationSumInches"].fillna(0)

data[weather_vars[2:]] = data[weather_vars[2:]].round(1)
data.to_csv("data/raw/austin_daily_weather.csv", index=False)
print(f"\nCleaned daily data: {len(data)} days, {data['Date'].min().date()} to {data['Date'].max().date()}")


# ---------------------------------------------------------------------------
# 4. Feature engineering (same features as the club's preprocessing)
# ---------------------------------------------------------------------------

data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day
data["DayOfYear"] = data["Date"].dt.dayofyear
data["Season"] = data["Month"].map({12: "Winter", 1: "Winter", 2: "Winter",
                                    3: "Spring", 4: "Spring", 5: "Spring",
                                    6: "Summer", 7: "Summer", 8: "Summer",
                                    9: "Fall", 10: "Fall", 11: "Fall"})

data["DailyTempRange"] = data["TempHighF"] - data["TempLowF"]
data["TempAvgF_squared"] = data["TempAvgF"] ** 2
data["HumidityAvgPercent_squared"] = data["HumidityAvgPercent"] ** 2
data["Pressure_squared"] = data["sealevelpressure"] ** 2
data["TempPressure"] = data["TempAvgF"] * data["sealevelpressure"]

data["PrevDayTemp"] = data["TempAvgF"].shift(1)
data["PrevDayHumidity"] = data["HumidityAvgPercent"].shift(1)
data["TempAvg_7day"] = data["TempAvgF"].rolling(window=7, min_periods=1).mean()
data["HumidityAvg_7day"] = data["HumidityAvgPercent"].rolling(window=7, min_periods=1).mean()


# ---------------------------------------------------------------------------
# 5. Time-ordered split: first 70% train, next 15% validation, last 15% test
# ---------------------------------------------------------------------------

n = len(data)
train_end, val_end = int(n * 0.70), int(n * 0.85)
splits = {"train": data.iloc[:train_end],
          "validation": data.iloc[train_end:val_end],
          "test": data.iloc[val_end:]}

print("\nSplits:")
for name, part in splits.items():
    part.to_csv(f"data/processed/{name}_data.csv", index=False)
    print(f"  {name:10s} {len(part):5d} days  {part['Date'].min().date()} to {part['Date'].max().date()}")
