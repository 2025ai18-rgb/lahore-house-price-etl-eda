"""
ETL + EDA pipeline for Lahore house prices.

EXTRACT   data is downloaded from the Kaggle API (login key stored in .env, read with pydantic-settings)
TRANSFORM cleaned with pandas
VALIDATE  every row is checked with a Pydantic model
LOAD      saved to SQLite (lahore_etl.db) and to CSV (clean_lahore_data.csv)
EDA       summary statistics, correlations and charts (eda_report.png)

How to run:
    1) copy .env.example to .env and put your Kaggle API token (or username and key) in it
    2) python 01_EXTRACT.py                      # downloads the data from the Kaggle API
       python 01_EXTRACT.py --csv raw_zameen.csv # offline backup: use a CSV you already have
"""

import argparse
import io
import sqlite3
import sys
import time
import zipfile
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # saves image without popping up a GUI window
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

# Kaggle dataset: "House Price Prediction Zameen.com dataset" (listings from all over Pakistan)
KAGGLE_DATASET = "howisusmanali/house-price-prediction-zameencom-dataset"
RAW_COPY = "raw_zameen.csv"            # raw download is kept here (not pushed to GitHub)
DB_FILE = "lahore_etl.db"              # SQLite output (table: properties)
CSV_FILE = "clean_lahore_data.csv"     # CSV output
MAX_TRIES = 3                          # API call attempts when Kaggle gives a temporary error
SQFT_PER_UNIT = {"Marla": 272.25, "Kanal": 5445.0}   # 1 Marla = 272.25 sq ft, 1 Kanal = 20 Marla
EXPECTED_COLUMNS = [
    "area", "bedrooms", "bathrooms", "location", "property_type",
    "number_floors", "year_built", "price",
]


class PropertyRecord(BaseModel):
    """Schema to check each row before saving."""
    area: float = Field(..., gt=0)
    bedrooms: int = Field(..., ge=0)
    bathrooms: float = Field(..., ge=0)
    location: str = Field(..., min_length=1)
    property_type: str = Field(..., min_length=1)
    number_floors: Optional[int] = Field(default=1, ge=1)
    year_built: Optional[int] = Field(default=2000, ge=1800)
    price: float = Field(..., gt=0)


class KaggleSettings(BaseSettings):
    """Reads the Kaggle login from the .env file (or from environment variables).
    The key is never written in the code and .env is never pushed to GitHub."""
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    kaggle_api_token: Optional[str] = None     # new style: one API token
    kaggle_username: Optional[str] = None      # old style: username + key
    kaggle_key: Optional[str] = None


# ----------------------------------------------------------------- EXTRACT
def extract_from_api():
    """Download the dataset through the Kaggle API. The login is read from the .env file."""
    settings = KaggleSettings()                                  # pydantic-settings reads .env
    auth, headers = None, {}
    if settings.kaggle_api_token:
        headers["Authorization"] = f"Bearer {settings.kaggle_api_token}"
    elif settings.kaggle_username and settings.kaggle_key:
        auth = (settings.kaggle_username, settings.kaggle_key)   # HTTP basic authentication
    else:
        sys.exit("No Kaggle login found. Copy .env.example to .env and fill in KAGGLE_API_TOKEN "
                 "(or KAGGLE_USERNAME and KAGGLE_KEY).")

    # endpoint: /datasets/download/{owner}/{dataset}  (owner and dataset are path parameters, no query parameters)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
    print(f"--- [EXTRACT] Calling the Kaggle API: GET {url} ---")

    resp = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            resp = requests.get(url, auth=auth, headers=headers, timeout=300)
        except requests.exceptions.RequestException as err:      # no internet, timeout, ...
            print(f"Attempt {attempt} of {MAX_TRIES}: request failed ({type(err).__name__})")
            resp = None
        else:
            print(f"Attempt {attempt} of {MAX_TRIES}: status code {resp.status_code}")   # 200 = OK
            if resp.status_code != 429 and resp.status_code < 500:
                break                                            # success, or an error that retrying cannot fix
            # 429 = too many requests, 5xx = server problem: temporary, so wait and try again
        if attempt < MAX_TRIES:
            wait = 2 ** attempt                                  # 2 s, 4 s
            retry_after = resp.headers.get("Retry-After", "") if resp is not None else ""
            if retry_after.isdigit():
                wait = int(retry_after)                          # use the wait time the server asks for
            print(f"Temporary problem. Waiting {wait} seconds before trying again...")
            time.sleep(wait)

    if resp is None or resp.status_code == 429 or resp.status_code >= 500:
        sys.exit(f"Kaggle API is not available after {MAX_TRIES} attempts. "
                 "Try again later, or use the offline backup: py 01_EXTRACT.py --csv raw_zameen.csv")
    if resp.status_code in (401, 403):
        sys.exit(f"Kaggle API refused the login (HTTP {resp.status_code}). Check the values in .env.")
    if resp.status_code == 404:
        sys.exit("Kaggle API says 404: the dataset name in KAGGLE_DATASET is wrong.")
    resp.raise_for_status()                                      # any other error stops here

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as f:
            raw = pd.read_csv(f)
    raw.to_csv(RAW_COPY, index=False)
    print(f"Downloaded {len(raw):,} rows from '{csv_name}' (raw copy saved as {RAW_COPY})")
    return raw


def extract_rows(csv_file=None):
    """Get the raw rows from the Kaggle API (default) or from a local CSV (offline backup)."""
    if csv_file:
        print(f"--- [EXTRACT] Reading local file {csv_file} (offline backup) ---")
        raw = pd.read_csv(csv_file)
    else:
        raw = extract_from_api()
    return to_project_schema(raw)


def to_project_schema(raw):
    """Keep Lahore listings for sale and build the columns used by the project."""
    if "city" not in raw.columns:       # already in the project format
        return raw
    df = raw[(raw["city"] == "Lahore") & (raw["purpose"] == "For Sale")].copy()
    print(f"Lahore listings for sale: {len(df):,}")
    # the dataset gives the area as a number plus a unit (Marla / Kanal) -> convert to sq ft
    area_sqft = pd.to_numeric(df["Area Size"], errors="coerce") * df["Area Type"].map(SQFT_PER_UNIT)
    return pd.DataFrame({
        "area": area_sqft,
        "bedrooms": pd.to_numeric(df["bedrooms"], errors="coerce"),
        "bathrooms": pd.to_numeric(df["baths"], errors="coerce"),
        "location": df["location"],
        "property_type": df["property_type"],
        "price": pd.to_numeric(df["price"], errors="coerce"),
    })


# --------------------------------------------------------------- TRANSFORM
def clean_data(df):
    """Clean raw rows: drop missing/duplicates, normalize text, remove outliers, fill defaults."""
    print("--- [TRANSFORM] Cleaning data with pandas ---")
    start_count = len(df)
    df = df.copy()

    for col in EXPECTED_COLUMNS:                 # make sure all expected columns exist
        if col not in df.columns:
            df[col] = None
    df = df[EXPECTED_COLUMNS]

    # Drop rows missing core fields, then invalid values and duplicates
    df = df.dropna(subset=["area", "price", "bedrooms", "bathrooms", "location", "property_type"])
    df = df[(df["area"] > 0) & (df["price"] > 0) & (df["bedrooms"] >= 0) & (df["bathrooms"] >= 0)]
    df = df.drop_duplicates().copy()

    # Clean text fields
    df["location"] = df["location"].astype(str).str.strip().str.title()
    df["property_type"] = df["property_type"].astype(str).str.strip().str.title()

    # Fill optional fields (this dataset has no floors / year built)
    df["number_floors"] = df["number_floors"].fillna(1)
    df["year_built"] = df["year_built"].fillna(2000)

    # Remove extreme outliers (below 1st / above 99th percentile of price and area)
    if len(df) >= 30:
        for col in ["price", "area"]:
            lo, hi = df[col].quantile([0.01, 0.99])
            df = df[df[col].between(lo, hi)]
        df = df[(df["bedrooms"] <= 10) & (df["bathrooms"] <= 10)]

    # Group rare locations (< 30 listings) as "Other"
    counts = df["location"].value_counts()
    rare = counts[counts < 30].index
    df["location"] = df["location"].where(~df["location"].isin(rare), "Other")

    print(f"Rows: {start_count:,} -> {len(df):,} (removed {start_count - len(df):,})")
    return df


# ---------------------------------------------------------------- VALIDATE
def validate_rows(df):
    """Validate each row with Pydantic and keep only valid records."""
    print("--- [VALIDATE] Checking rows with Pydantic ---")
    valid_rows, rejected = [], 0
    for idx, row in df.iterrows():
        try:
            valid_rows.append(PropertyRecord(**row.to_dict()).model_dump())
        except ValidationError as err:
            rejected += 1
            if rejected <= 5:
                print(f"  Skipped row {idx} (issue in: {[e['loc'][0] for e in err.errors()]})")
    print(f"Valid: {len(valid_rows):,} | Rejected: {rejected:,}")
    return pd.DataFrame(valid_rows)


# -------------------------------------------------------------------- LOAD
def save_outputs(df):
    """Write the cleaned and validated rows into SQLite and into a CSV file."""
    print("--- [LOAD] Saving the data ---")
    conn = sqlite3.connect(DB_FILE)
    df.to_sql("properties", conn, if_exists="replace", index=False)
    conn.close()
    df.to_csv(CSV_FILE, index=False)
    print(f"Saved {len(df):,} rows into '{DB_FILE}' (table: properties) and '{CSV_FILE}'")


# --------------------------------------------------------------------- EDA
def run_eda():
    """Print summary statistics and findings, and save 3 EDA charts."""
    print("\n--- [EDA] Exploratory Data Analysis ---")
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql("SELECT * FROM properties", conn)
    conn.close()
    if df.empty:
        print("Database table is empty, skipping EDA.")
        return

    print(df.describe().round(1))
    # number_floors / year_built are constant here (the dataset has no such columns) -> skip them
    num = df.select_dtypes("number")
    num = num.loc[:, num.nunique() > 1]
    print("\nCorrelation with price:")
    print(num.corr()["price"].sort_values(ascending=False).round(3))

    named = df[df["location"] != "Other"]                            # "Other" = grouped rare areas
    top_locs = named["location"].value_counts().head(10).index       # most listed locations
    avg_by_loc = (named[named["location"].isin(top_locs)].groupby("location")["price"].mean() / 1e6).sort_values()
    print("\nFindings:")
    print(f"- Median price is {df['price'].median() / 1e6:.1f} million PKR for a median area of "
          f"{df['area'].median():,.0f} sq ft.")
    print(f"- Among the 10 most listed locations, {avg_by_loc.index[-1]} is the most expensive "
          f"({avg_by_loc.iloc[-1]:.1f}M PKR on average) and {avg_by_loc.index[0]} the cheapest "
          f"({avg_by_loc.iloc[0]:.1f}M PKR).")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df["price"] / 1e6, kde=True, color="#0f6b55", ax=axes[0])
    axes[0].set(title="Price distribution", xlabel="Price (million PKR)")

    sample = named[named["location"].isin(top_locs)]
    sample = sample.sample(min(3000, len(sample)), random_state=1)
    sns.scatterplot(x="area", y=sample["price"] / 1e6, data=sample, hue="location", alpha=0.6, ax=axes[1])
    axes[1].set(title="Area vs price (10 most listed locations)", xlabel="Area (sq ft)",
                ylabel="Price (million PKR)")
    axes[1].legend(fontsize=7)

    avg_by_loc.plot.barh(color="#e0a22d", ax=axes[2])
    axes[2].set(title="Average price by location (10 most listed)", xlabel="Million PKR")

    plt.tight_layout()
    plt.savefig("eda_report.png", dpi=130)
    print("\nSaved charts to eda_report.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ETL + EDA pipeline for Lahore house prices")
    ap.add_argument("--csv", help="offline backup: read this CSV instead of calling the Kaggle API")
    args = ap.parse_args()

    raw_df = extract_rows(args.csv)
    cleaned_df = clean_data(raw_df)
    validated_df = validate_rows(cleaned_df)

    if validated_df.empty:
        print("No valid rows left after validation.")
    else:
        save_outputs(validated_df)
        run_eda()
    print("\nDone.")
