# Lahore House Price Prediction: ETL + EDA Pipeline Project 1
**Live web app:** [Lahore House Prices: ETL + EDA dashboard](https://lahore-house-price-etl-eda-yuj6mhq5fm6kejnufxq6dh.streamlit.app/)
An ETL + EDA pipeline for house prices in Lahore, a Streamlit dashboard for the cleaned data, and a small
FastAPI service that predicts a price from it.

## Dataset
- **Source:** "House Price Prediction Zameen.com dataset" on Kaggle
  ([link](https://www.kaggle.com/datasets/howisusmanali/house-price-prediction-zameencom-dataset)),
  listings from all over Pakistan (168,446 rows).
- **Why this dataset:** it is real listing data with the main things that decide a house price
  (area, bedrooms, bathrooms, location, property type, price).
- The data is a few years old, so prices reflect that period.

## ETL pipeline (`01_EXTRACT.py`)
1. **Extract:** the dataset is downloaded through the **Kaggle API**. The Kaggle username and key are read
   from a `.env` file (never written in the code and never pushed to GitHub).
2. **Transform (pandas):** keep Lahore listings that are for sale (41,427 rows); convert the area from
   Marla / Kanal to square feet; drop missing values, invalid values and duplicates; clean the text;
   remove extreme outliers (below the 1st / above the 99th percentile of price and area); group
   locations with fewer than 30 listings as "Other".
3. **Validate (Pydantic):** every row is checked with the `PropertyRecord` model (positive area and price,
   non-negative bedrooms and bathrooms, and so on). Invalid rows are skipped.
4. **Load:** the clean data (21,186 rows) is saved to **SQLite** (`lahore_etl.db`, table `properties`)
   and to **CSV** (`clean_lahore_data.csv`).

## EDA
Printed summary statistics, correlation with price and a short list of findings, and 3 charts in
`eda_report.png`: price distribution, area vs price for the 10 most listed locations, and average price
by location. Area is by far the strongest driver of price (correlation about 0.82), followed by bedrooms
and bathrooms, and prices differ a lot between locations.

## Streamlit dashboard (`streamlit_app.py`)
Reads `clean_lahore_data.csv` and shows an ETL summary, a filterable data table, charts (price
distribution, area vs price, average price by location, price by bedrooms) and a correlation heatmap.

## FastAPI service (`app.py`)
Trains a Gradient Boosting model on the rows in `lahore_etl.db` and serves `/health`, `/meta`, `/metrics`
and `/predict` (interactive docs at `/docs`). On the test split it reaches R² about 0.81. It is meant for
demonstration and uses only a few features, so it is not a market valuation. Example request to `POST /predict`:
```json
{"area": 2700, "bedrooms": 4, "bathrooms": 4, "location": "Dha Defence",
 "property_type": "House", "number_floors": 1, "year_built": 2015}
```

## Run it
```
py -m pip install -r requirements.txt
copy .env.example .env                   # then open .env and put in your Kaggle username and key
py 01_EXTRACT.py                         # Kaggle API -> clean -> validate -> SQLite + CSV -> charts
py -m streamlit run streamlit_app.py     # dashboard
py -m uvicorn app:app --port 8000        # API, then open http://127.0.0.1:8000/docs
```
To get a Kaggle key: Kaggle -> your profile -> Settings -> API -> Create New Token.
Offline backup for the pipeline: `py 01_EXTRACT.py --csv raw_zameen.csv`.

## Files
- `01_EXTRACT.py`: the ETL + EDA pipeline
- `.env.example`: template for the Kaggle key (the real `.env` is not pushed)
- `streamlit_app.py`: dashboard; `app.py`: FastAPI service
- `clean_lahore_data.csv`, `lahore_etl.db`, `eda_report.png`: outputs of the pipeline
- `requirements.txt`: packages
