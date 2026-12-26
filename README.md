# German Rent Prediction

**What should this flat cost? The model estimates the monthly base rent (*Kaltmiete*) of a German flat, gives a realistic range, and shows what pushes the price up or down.**

[![CI](https://github.com/ghefarshalhoup/german-rent-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ghefarshalhoup/german-rent-prediction/actions/workflows/ci.yml)

**[See the interactive charts →](https://ghefarshalhoup.github.io/german-rent-prediction/)**

![The app: a flat in Berlin described in a form, its estimated rent, and a chart of what moves the price](reports/figures/app.png)

## Results

Trained on ImmoScout24 listings from 2018 and 2019, then tested on **69,134 flats from 2020 that it had never seen**.

| | This model | City median rent × size |
|---|---:|---:|
| Average error | **€74.70 a month** | €129.10 |
| Typical (median) error | **8.0% of the rent** | 13.9% |
| Estimates within 10% of the real rent | **59%** | 38% |

That is 42% less error than the simple rule. The 80% price range contained the real rent 78.9% of the time.

## What drives rent

- **Location comes first.** The district alone moves an estimate by 14% on average.
- **The ad text helps.** Words like *möbliert* or *Altbau* lower the average error by €3.50. Every number is removed first, because some ads state their own rent.
- **East and West differ, and the flats don't explain it.** Eastern flats cost 34% less per m². Comparing similar flats still leaves a gap of 28%.
- **A fitted kitchen goes with 6.3% higher rent** in the same postcode, a balcony or lift with 4.1%. These are links, not proof of cause.

## The decision that shaped it

**I chose the test that made the model look worse.** The same flat is often listed again months later. If you split the data at random, the model meets flats in the test that it already saw in training, and its average error looks like €70.

So I tested only on later flats that never appeared in training. That error was €78, and it is the one to trust. The final model, which also reads the ad text, brought it down to €74.70.

![The error looks smaller with a random split than with unseen flats](reports/figures/split_effect.png)

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free Kaggle account for the data, which I may not redistribute.

```bash
uv sync
uv run pytest                                  # uses made-up data, no download needed

# Put immo_data.csv in data/raw/ first, see data/README.md
uv run python -m rentpred.pipeline             # about 8 minutes on a 24-thread CPU
uv run streamlit run app/streamlit_app.py
```

The trained models aren't in the repository, so the app needs the pipeline to run once.

## How it works

| Step | Tools | Where |
|---|---|---|
| Clean 268,850 listings, with every rule logged | SQL, DuckDB | [sql/clean.sql](sql/clean.sql) |
| Measure what each feature is worth | Regression with postcode effects | [stats.py](src/rentpred/stats.py) |
| Predict the rent and its range | LightGBM, conformal intervals | [model.py](src/rentpred/model.py) |
| Explain each estimate | SHAP | [explain.py](src/rentpred/explain.py) |
| Show it | Streamlit | [app/](app/streamlit_app.py) |

Every finding, confidence interval and validation step is in [Results and methods](docs/METHODS.md).

## Limits

- These are asking rents from 2018 to 2020. Today's rents are higher.
- Location stops at the postcode and district. The model can't see noise, light or the view.
- Berlin is the weakest spot: the price range held for 72.8% of flats there.

## About

Made by [Ghefar Shalhoup](https://github.com/ghefarshalhoup), with Claude as a coding assistant.

Code: [MIT](LICENSE). The dataset belongs to its [original authors](data/README.md) and isn't covered by this licence.
