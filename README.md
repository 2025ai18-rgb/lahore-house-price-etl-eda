# Lahore House Price Prediction: scikit-learn ML Pipeline (Project 2)

**Live web app:** [Lahore House Price Predictor](https://lahore-house-price-sklearn-pipeline-nu75hzcysegcempra3cos2.streamlit.app/)

An end-to-end scikit-learn pipeline that predicts the sale price (PKR) of houses in Lahore.
It combines preprocessing and a model in one `Pipeline`, uses cross-validated hyperparameter
search, and is evaluated once on a held-out test set.

## Dataset
- **Source:** "House Price Prediction Zameen.com dataset" (Kaggle), file `zameen-updated.csv`
  (168,446 listings across Pakistan, 20 columns). [kaggle dataset](https://www.kaggle.com/datasets/howisusmanali/house-price-prediction-zameencom-dataset)
- **Note:** the dataset is about 4 years old, so prices reflect that period, not today's market.
- **Filtering (`prepare_lahore.py`):** only listings with `city = Lahore` and `purpose = For Sale`
  were kept (41,427 rows). Area was converted to sq ft from `Area Size` and `Area Type`
  (1 Marla = 272.25 sq ft, 1 Kanal = 5,445 sq ft). Invalid values and extreme outliers
  (outside the 1st to 99th percentile of price and area) were removed, and locations with fewer
  than 30 listings were grouped as "Other".
- **Final dataset:** 20,192 rows, 146 locations. About 95% of listings are houses
  (19,292 houses, 769 flats, and a few other types), so the model mainly reflects houses.

**Features:** `area` (sq ft), `bedrooms`, `bathrooms`, `location`, `property_type`.
**Target:** `price` (PKR).

## Pipeline
1. **Split first:** 80% train (16,153) / 20% test (4,039), `random_state=42`. The test set is not used until the end, which prevents data leakage.
2. **Preprocessing (`ColumnTransformer`):**
   - numeric: median imputation + `StandardScaler`
   - categorical: most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`
3. **Target transform:** `log1p` on price (prices are right-skewed); predictions are converted back to PKR.
4. **Models:** Dummy (mean) and Ridge as baselines; RandomForest and GradientBoosting tuned with
   `RandomizedSearchCV` (15 candidates each, 5-fold CV, scoring = RMSE).
5. **Final evaluation:** the best model by CV is evaluated once on the test set.

## Results

**5-fold cross-validation (train set)**

| Model | CV RMSE (PKR) | CV MAE (PKR) | CV R² |
|---|---|---|---|
| GradientBoosting (tuned) | 8,835,693 | 4,381,980 | 0.821 |
| RandomForest (tuned) | 9,013,927 | 4,515,984 | 0.814 |
| Ridge | 14,785,534 | 6,376,200 | 0.498 |
| Dummy (mean) | 21,888,638 | 12,991,827 | -0.095 |

**Final test set (GradientBoosting)**

| Metric | Value |
|---|---|
| RMSE | 9,271,806 PKR |
| MAE | 4,410,855 PKR |
| R² | 0.812 |
| MAPE | 20.5% |

Best parameters: `n_estimators=400`, `max_depth=3`, `learning_rate=0.1`, `subsample=0.85`.

The test results are close to the cross-validation results, which suggests the model generalizes
and is not overfitted. The tuned models clearly beat both baselines.

**Limitations:**
- The model tends to underpredict very expensive houses, and errors grow with price
  (heteroscedastic residuals). RMSE is much larger than MAE for this reason.
- The dataset has no exact address, property condition, or year built, so houses with the same
  size and location can still have very different prices.
- Tree-based models cannot predict beyond the price range seen in training, and there are few
  very expensive houses in the data.
- The data is a few years old, and about 95% of the listings are houses.
- Outlier removal (1st to 99th percentile) and the grouping of rare locations into "Other" in `prepare_lahore.py` were done on the whole
  dataset before the train/test split. The percentile cut-offs were therefore computed with the test rows included, which is a small leak
  that can make the test score slightly optimistic. A stricter version would do these steps inside the training part only.

**Possible improvements:** use the `latitude` / `longitude` columns, add more features, or try
other models.

## Plots
Created in `project2_outputs/` when the script runs (copies are included in this repo):
- `pred_vs_actual.png`: predictions are close to the ideal line for most houses and fall below it for very expensive ones.
- `residuals.png`: residuals are centred around zero, but spread out as price increases.
- `feature_importance.png`: permutation importance on the test set. `area` is by far the most important feature, followed by `location` and `bedrooms`; `property_type` and `bathrooms` add very little.

## Run it
```
py -m pip install -r requirements.txt
py prepare_lahore.py                                   # needs zameen-updated.csv
py project2_sklearn_pipeline.py --csv lahore_data.csv   # writes results to project2_outputs/
py -m streamlit run streamlit_app.py                    # optional: run the web app locally
```

## Files
- `prepare_lahore.py`: filters and cleans the raw Zameen.com data
- `project2_sklearn_pipeline.py`: preprocessing, cross-validation, tuning, evaluation, plots, model saving
- `streamlit_app.py` and `predictor.py`: Streamlit web app that loads the saved pipeline and predicts prices
- `lahore_data.csv`: the cleaned Lahore dataset used for training
- `house_price_pipeline.joblib`: the saved scikit-learn pipeline (preprocessing + model)
- `cv_results.csv`, `test_metrics.json`, `feature_importance.png`, `pred_vs_actual.png`, `residuals.png`: results and plots
