"""Streamlit dashboard for Project 1: ETL + EDA on Lahore house prices.
It reads the cleaned CSV that the ETL pipeline (01_EXTRACT.py) writes: clean_lahore_data.csv.
Run: py -m streamlit run streamlit_app.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
CSV_NAME = "clean_lahore_data.csv"

st.set_page_config(page_title="Lahore House Prices: ETL + EDA", page_icon="🏠", layout="wide")


@st.cache_data
def load_data():
    # the CSV can sit next to this file or one folder above it (repo root)
    for folder in (HERE, HERE.parent, Path.cwd()):
        path = folder / CSV_NAME
        if path.exists():
            return pd.read_csv(path)
    return None


df = load_data()
st.title("🏠 Lahore House Prices: ETL + EDA")
st.caption("Dashboard for the cleaned Zameen.com data produced by the ETL pipeline "
           "(Kaggle API, pandas cleaning, Pydantic validation, SQLite + CSV).")
if df is None:
    st.error(f"Could not find {CSV_NAME}. Run 01_EXTRACT.py first and keep the CSV in the repo.")
    st.stop()

# ------------------------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
locations = sorted(df["location"].unique())
chosen_locs = st.sidebar.multiselect("Location (empty = all)", locations)
types = sorted(df["property_type"].unique())
chosen_types = st.sidebar.multiselect("Property type (empty = all)", types)
p_lo, p_hi = float(df["price"].min() / 1e6), float(df["price"].max() / 1e6)
price_rng = st.sidebar.slider("Price (million PKR)", p_lo, p_hi, (p_lo, p_hi))
a_lo, a_hi = int(df["area"].min()), int(df["area"].max())
area_rng = st.sidebar.slider("Area (sq ft)", a_lo, a_hi, (a_lo, a_hi))
bed_rng = st.sidebar.slider("Bedrooms", int(df["bedrooms"].min()), int(df["bedrooms"].max()),
                            (int(df["bedrooms"].min()), int(df["bedrooms"].max())))

f = df.copy()
if chosen_locs:
    f = f[f["location"].isin(chosen_locs)]
if chosen_types:
    f = f[f["property_type"].isin(chosen_types)]
f = f[f["price"].between(price_rng[0] * 1e6, price_rng[1] * 1e6)
      & f["area"].between(*area_rng) & f["bedrooms"].between(*bed_rng)]

tab_etl, tab_data, tab_charts, tab_corr = st.tabs(["ETL summary", "Data", "Charts", "Correlation"])

# --------------------------------------------------------------------- ETL summary
with tab_etl:
    st.subheader("What the pipeline did")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw listings (Pakistan)", "168,446")
    c2.metric("Lahore, for sale", "41,427")
    c3.metric("After cleaning", f"{len(df):,}")
    c4.metric("Rejected by Pydantic", "0")
    st.markdown(
        "1. **Extract:** the Zameen.com dataset is downloaded from Kaggle with the Kaggle API "
        "(the key is stored in a `.env` file).\n"
        "2. **Transform (pandas):** keep Lahore listings for sale, convert Marla / Kanal to square feet, "
        "drop missing values, invalid values and duplicates, remove extreme outliers "
        "(below the 1st / above the 99th percentile of price and area) and group rare locations as \"Other\".\n"
        "3. **Validate (Pydantic):** every row is checked against the `PropertyRecord` schema.\n"
        "4. **Load:** the clean data is saved to SQLite and to this CSV file.")
    st.caption("The first three numbers come from the last run of the pipeline; the cleaned row count is read "
               "from the CSV. The data is a few years old.")

# ---------------------------------------------------------------------------- Data
with tab_data:
    if f.empty:
        st.warning("No listings match these filters.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Listings shown", f"{len(f):,}")
        m2.metric("Median price", f"{f['price'].median() / 1e6:.1f}M PKR")
        m3.metric("Median area", f"{f['area'].median():,.0f} sq ft")
        m4.metric("Median bedrooms", f"{f['bedrooms'].median():.0f}")
        st.dataframe(f.head(500), width="stretch")
        st.caption("Showing the first 500 rows of the filtered data.")
        st.download_button("Download filtered data (CSV)", f.to_csv(index=False).encode(),
                           file_name="filtered_lahore_data.csv", mime="text/csv")
        st.subheader("Summary statistics")
        st.dataframe(f[["area", "bedrooms", "bathrooms", "price"]].describe().round(1),
                     width="stretch")

# -------------------------------------------------------------------------- Charts
with tab_charts:
    if f.empty:
        st.warning("No listings match these filters.")
    else:
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(f["price"] / 1e6, bins=40, color="#0f6b55")
            ax.set(title="Price distribution", xlabel="Price (million PKR)", ylabel="Listings")
            st.pyplot(fig)
            st.caption("This histogram shows how house prices are distributed across the selected listings.")
            plt.close(fig)
        with right:
            sample = f.sample(min(3000, len(f)), random_state=1)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(sample["area"], sample["price"] / 1e6, s=8, alpha=0.4, color="#e0a22d")
            ax.set(title="Area vs price", xlabel="Area (sq ft)", ylabel="Price (million PKR)")
            st.pyplot(fig)
            st.caption("This scatter plot shows the relationship between property area and house price.")
            plt.close(fig)

        left, right = st.columns(2)
        with left:
            top = f["location"].value_counts().head(15).index
            avg = (f[f["location"].isin(top)].groupby("location")["price"].mean() / 1e6).sort_values()
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.barh(avg.index, avg.values, color="#0f6b55")
            ax.set(title="Average price, 15 most listed locations", xlabel="Million PKR")
            st.pyplot(fig)
            st.caption("This chart compares the average house prices in the 15 most listed locations.")
            plt.close(fig)
        with right:
            groups = [(b, g["price"].values / 1e6) for b, g in f.groupby("bedrooms") if len(g) >= 5]
            fig, ax = plt.subplots(figsize=(6, 5))
            if groups:
                ax.boxplot([g for _, g in groups], showfliers=False)
                ax.set_xticklabels([str(int(b)) for b, _ in groups])
            ax.set(title="Price by number of bedrooms", xlabel="Bedrooms", ylabel="Price (million PKR)")
            st.pyplot(fig)
            st.caption("This box plot compares house prices according to the number of bedrooms.")
            plt.close(fig)

# ------------------------------------------------------------------- Correlation
with tab_corr:
    num = f[["area", "bedrooms", "bathrooms", "price"]]
    if len(num) < 3:
        st.warning("Not enough listings for a correlation with these filters.")
    else:
        corr = num.corr().round(2)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45)
        ax.set_yticks(range(len(corr)), corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im)
        st.pyplot(fig)
        st.caption("This heatmap shows the correlation between area, bedrooms, bathrooms, and price.")
        plt.close(fig)
        st.write(f"Correlation of price with area: **{corr.loc['area', 'price']:.2f}**, with bedrooms: "
                 f"**{corr.loc['bedrooms', 'price']:.2f}**, with bathrooms: **{corr.loc['bathrooms', 'price']:.2f}**. "
                 "Area is by far the strongest driver of price.")
