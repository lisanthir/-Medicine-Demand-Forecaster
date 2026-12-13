# Medicine Demand Forecaster

A machine learning prototype that forecasts next week's pharmacy sales for each drug category and warns when a batch of medicine may expire before it is sold.

Built for the SALVO AI/ML Project Development track.

## Problem

Pharmacies can overstock medicines that then expire, or run out of stock that people need. Better demand forecasts help plan stock and reduce expiry waste.

## Solution

1. Learn patterns from past weekly sales using machine learning.
2. Predict next week's demand for a drug category.
3. Compare the forecast with the stock a user enters and show how many units may remain unsold at expiry.

## Dataset

[Pharma Sales Data](https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data) from Kaggle (about 600,000 transactions from one pharmacy, 2014 to 2019).

Only `salesweekly.csv` is used. It holds weekly sales for eight drug categories (ATC codes):

`M01AB`, `M01AE`, `N02BA`, `N02BE`, `N05B`, `N05C`, `R03`, `R06`

**Inputs (features):** sales this week, last week, two weeks ago, the 4-week average and the month.

**Target:** next week's sales.

**Models compared:**

| Model | Role |
|---|---|
| Baseline | Predicts next week = this week |
| Linear Regression | Simple ML model |
| Random Forest | Averages many decision trees |

**Type of ML used:** Supervised learning (regression) applied to time-series
forecasting. Past weekly sales are converted into lag features, and the
models (Linear Regression and Random Forest) learn to predict next
week's sales, a numeric value. Models are evaluated with MAE on a
time-based split.

**Evaluation:**

- Data is split by time and never shuffled: older weeks for training, then 26 weeks to choose the best model, then the latest 26 weeks for a final test.
- Models are scored with MAE (mean absolute error), the average number of units the prediction is off by. Lower is better.
- The model with the lowest validation error is chosen for each category, including the baseline if nothing beats it.
- The chosen model is refit on all data for use in the app.

## Where AI/ML Is Used

- Linear Regression and Random Forest learn demand patterns from past sales.
- The trained model predicts next week's sales for each category.
- Models are compared with a simple baseline on weeks they did not see during training.
- The expiry warning is a calculation on top of the forecast (see below), not a model.

## Results

Final test on the latest 26 weeks (MAE, lower is better). Full table in `results.csv`.

| Category | Chosen model | Test MAE | Baseline MAE |
|---|---|---|---|
| M01AB | Linear Regression | 5.65 | 8.20 |
| M01AE | Baseline(same as this week)| 7.56 | 7.56 |
| N02BA | Linear Regression | 4.23 | 4.72 |
| N02BE | Random Forest | 31.76 | 36.59 |
| N05B | Linear Regression | 10.60 | 13.28 |
| N05C | Linear Regression | 2.50 | 3.54 |
| R03 | Linear Regression | 16.69 | 16.39 |
| R06 | Random Forest | 6.69 | 7.47 |

**Findings**

- The chosen model beat the baseline on most categories, but the gains are modest.
- For M01AE the baseline won on the validation weeks, so it was chosen.
- For R03 the chosen model was slightly worse than the baseline on the final test weeks.

Actual vs. predicted plots are saved as `plot_<category>.png`, for example:

![R03 forecast](plot_R03.png)

## Expiry Risk Warning

The app asks for the units in a batch and the weeks until expiry, then calculates:

```
expected sales = predicted weekly sales x weeks until expiry
units at risk  = max(0, stock - expected sales)
```

It assumes demand stays at the predicted level and that this batch is sold first. Stock and expiry values are sample inputs entered by the user; the dataset does not contain them.

## Project Structure

```
features.py        Data loading and feature creation
train.py           Trains and compares models, saves results and plots
app.py             Streamlit app
requirements.txt   Python libraries
results.csv        Test results per category
plot_*.png         Actual vs. predicted plots
```

## How to Run

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Run `train.py` first. It creates `models.joblib` and `results.csv`, which the app needs.

If the first or last week of the data looks incomplete, set `TRIM_START` or `TRIM_END` to `1` in `features.py` and train again.

## Limitations

- The data comes from one pharmacy and ends on 2019-10-13, so "next week" means the week after the data ends.
- Forecasts are for drug categories, not individual medicines.
- Stock and expiry values are entered by the user.
- Multi-week estimates assume demand stays constant, so longer periods are less reliable.
- Improvements over the baseline are modest and not guaranteed for every category.
- This is a prototype, not a stocking guarantee or a professional recommendation.

## Future Improvements

- Add holidays and seasonal illness patterns as features.
- Use the daily data for more training examples.
- Try time-series models such as XGBoost or Prophet.
- Forecast several weeks ahead directly.
- Add stock and expiry tracking and reminders.

## Tech Stack

Python, pandas, scikit-learn, matplotlib, Streamlit, joblib
