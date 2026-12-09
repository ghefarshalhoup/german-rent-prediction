# German Rent Prediction

[![CI](https://github.com/ghefarshalhoup/german-rent-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ghefarshalhoup/german-rent-prediction/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

**[Project page with interactive charts →](https://ghefarshalhoup.github.io/german-rent-prediction/)**

Predicting the monthly base rent (*Kaltmiete*) of German apartments from **268,850 ImmoScout24 listings**
(2018–2020), and measuring what drives it. The project covers SQL data cleaning, a hedonic regression with
hypothesis tests, gradient boosting with features from German listing text, validation that does not leak,
calibrated price ranges, SHAP explanations and a Streamlit app.

## Results

Tested on **69,134 flats from the newest scrape (Feb 2020) that never appeared in training**:

| Metric | LightGBM + listing text | City-median baseline |
|---|---|---|
| Mean absolute error | **€74.7 / month** (95% CI 73.9–75.6) | €129.1 |
| Median error | **8.0% of rent** | 13.9% |
| Predictions within 10% | **59%** | 38% |
| R² | **0.92** | 0.79 |
| 80% price range covers | **78.9%** of real rents | – |

![Model comparison](reports/figures/model_comparison.png)

## Key findings

**1. What features are worth, comparing flats in the same postcode.** A hedonic regression with postcode fixed
effects (253,832 listings, standard errors clustered by city) puts a fitted kitchen at **+6.3%** rent per m²,
a balcony at **+4.1%** and a lift at **+4.1%**. First occupancy is worth **+12.9%** and a luxury interior
**+18.9%**. These are associations, not causal effects.

![Feature premiums](reports/figures/hedonic_effects.png)

**2. Rents rose 3.9% in 17 months, quality-adjusted.** Time dummies in the same regression give a hedonic rent
index: Sep 2018 = 100, Feb 2020 = **104.0** (95% CI 103.4–104.5).

**3. The East–West gap is mostly not about the flats.** The median East German flat costs **€5.71/m²** against
**€8.61/m²** in the West (Berlin excluded), a 34% gap. A random East German flat is cheaper per m² than a random
West German one **79%** of the time. Controlling for size, condition, age and amenities still leaves a gap of
**28%** (95% CI 21–34%), so the gap is about location and markets, not about the flats themselves.

**4. A random train/test split would overstate accuracy by 10%.** The same flat is often re-listed in a later
scrape, sometimes at a new price. With a random row split the model can "remember" flats, and its error looks
**€70** instead of the honest **€78**.

![Split effect](reports/figures/split_effect.png)

**5. The listing text adds real signal, after removing the leak.** 2.3% of ads state their own rent in the
text and 38% mention prices, so every number and currency token is stripped before the text is used. What is
left (words like *möbliert*, *Altbau*, *Dielenboden*) still lowers the error by **€3.5 per flat** (paired
bootstrap 95% CI €3.2–3.9).

**6. Prediction intervals need recent calibration data.** Conformal intervals calibrated on held-out 2019 flats
cover exactly 80% in-period but **78.9%** in Feb 2020, because rents kept rising and tree models cannot
extrapolate a trend. Calibrating on the most recent scrape and adding a time feature closed most of the gap
(from 77.7%). Berlin is the outlier at **72.8%** coverage: there the errors widened in *both* directions rather
than shifting, which fits the turbulence around Berlin's 2020 rent cap (*Mietendeckel*). That last point is a
hypothesis, not something this data can prove.

**7. Location dominates the prediction, and the listing text comes second.** By mean |SHAP value|, the district
moves a prediction by **14%** on average, the postcode by 5.7% and the city by 5.4%. The listing text is the
strongest single non-location feature (**9.9%**), ahead of living space (3.7%) and building age (2.1%). Building
age is not linear: flats from 1970–1990 are priced 3–4% below the pre-war stock, and new builds up to 6% above.

![SHAP importance](reports/figures/shap_importance.png)

## Approach

**Cleaning in SQL.** [`sql/clean.sql`](sql/clean.sql) runs in DuckDB. It renames and types the columns, nulls
implausible optional values (a building from the year 1000, floor 99), drops 1,080 rows with unusable rent or
size, and removes 13,938 exact re-posts, keeping the newest. Every rule's row count is logged in
[`reports/data_quality.json`](reports/data_quality.json).

**Exploration.** [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) covers distributions, location effects,
size and building age, missing values and the duplicate-listing problem that shaped the validation design.

**Statistics.** [`src/rentpred/stats.py`](src/rentpred/stats.py) fits OLS on log rent per m², absorbing 7,631
postcode fixed effects by demeaning (Frisch–Waugh–Lovell), with standard errors clustered by city. It also runs
a Mann–Whitney test with a bootstrap CI for the East–West gap. With n ≈ 250,000 every p-value is tiny, so the
report focuses on effect sizes and intervals.

**Models.** All models predict log(rent per m²); rent is recovered by multiplying with living space.

| Model | Features |
|---|---|
| City median × m² | the city's median rent per m², what a quick rent-index lookup gives |
| Ridge regression | one-hot categories, splines for size and building age, target-encoded locations |
| LightGBM | native categorical splits, missing values kept as information, cross-fitted target encoding for 419 cities, 8,684 districts and 7,631 postcodes |
| LightGBM + listing text | adds one stacked feature: an out-of-fold ridge prediction from TF-IDF of the German description (numbers removed) |

**Validation.** Train on Sep 2018, May 2019 and Oct 2019; test on Feb 2020, keeping only flats never seen
in training (matched on postcode, size, rooms and floor). Inside the training data, early stopping and interval
calibration use held-out *flats* (grouped splits), and model choice uses validation data only. The test set is
used once. For the app, both LightGBM variants are then refit on all four scrapes.

**Price ranges.** Conformalised quantile regression (Romano et al., 2019): LightGBM 10% and 90% quantile models,
widened by an offset learned on held-out flats so that 80% of real rents fall inside.

**Explanations.** SHAP TreeExplainer, both global (what matters overall) and per prediction in the app.

![SHAP beeswarm](reports/figures/shap_beeswarm.png)

## The app

```bash
uv run streamlit run app/streamlit_app.py
```

Pick a postcode, describe the flat, optionally paste the German ad text, and get the estimated base rent, an
80% range, the comparison with the city median and a chart of what pushes the estimate up or down. Two more tabs
show the market statistics and the model evaluation.

**Design note: an empty text box is not a missing description.** In the data, ads without a description are
mostly cheap flats (median €5.88/m² vs €7.56), so the text model reads "no text" as "cheap" and lowered app
estimates by about 12% when the box was left empty. The app therefore ships both evaluated variants and uses the
text model only when a description is pasted.

![App](reports/figures/app.png)

## Run it yourself

```bash
# 1. Download the data (free Kaggle account) and unzip immo_data.csv into data/raw/ — see data/README.md
# 2. Install and run the whole pipeline (about 8 minutes on a 24-thread CPU)
uv sync
uv run python -m rentpred.pipeline
# 3. Tests run on synthetic data, no download needed
uv run pytest
```

Docker: `docker build -t german-rent . && docker run -p 8501:8501 german-rent` (after the pipeline has written
`models/`).

## Project structure

```
sql/clean.sql              DuckDB cleaning rules, logged per rule
src/rentpred/
  data.py                  CSV -> DuckDB -> cleaned Parquet
  stats.py                 hedonic regression, rent index, East–West tests
  features.py              feature engineering, leak-free text feature
  model.py                 LightGBM point + conformal quantile models
  train.py                 temporal validation, baselines, model comparison
  evaluate.py              metrics, bootstrap CIs, figures
  explain.py               SHAP
  pipeline.py              runs every step
app/streamlit_app.py       the estimator
site/                      GitHub Pages project page, assembled from reports/ by site/build.sh
notebooks/01_eda.ipynb     exploratory analysis
reports/                   metrics.json, statistics, figures
tests/                     pytest on a synthetic dataset with known effects
```

## Limitations

- **Asking rents, not contract rents.** Listings show what landlords ask; signed rents can differ.
- **2018–2020 data.** Absolute levels are out of date; relationships age more slowly. The app says so.
- **Associations, not causes.** A balcony "premium" also captures whatever else balcony flats tend to have.
- **Location is coarse.** Postcodes and districts, no exact coordinates, noise or view.
- **Licence.** The dataset is "© Original Authors" on Kaggle, so it is not redistributed here.

## Tech stack

Python · DuckDB (SQL) · pandas · scikit-learn · LightGBM · statsmodels · SciPy · SHAP · matplotlib · Streamlit ·
pytest · ruff · uv · GitHub Actions · Docker
