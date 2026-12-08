"""Train and compare weekly demand forecasting models."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from features import CATEGORIES, FEATURES, load_data, make_features

TEST_WEEKS = 26   # final check
VAL_WEEKS = 26    # used to choose the model
BASELINE = "Baseline (same as this week)"


def new_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42),
    }


def main():
    data = load_data("salesweekly.csv")
    print("First weeks:\n", data.head(3))
    print("Last weeks:\n", data.tail(3))

    saved, results = {}, []

    for category in CATEGORIES:
        df = make_features(data[category]).dropna()
        test = df.iloc[-TEST_WEEKS:]
        val = df.iloc[-(TEST_WEEKS + VAL_WEEKS):-TEST_WEEKS]
        train = df.iloc[:-(TEST_WEEKS + VAL_WEEKS)]

        # 1. Choose the model using the validation weeks
        scores = {BASELINE: mean_absolute_error(val["target"], val["this_week"])}
        for name, model in new_models().items():
            model.fit(train[FEATURES], train["target"])
            scores[name] = mean_absolute_error(val["target"], model.predict(val[FEATURES]))
        best = min(scores, key=scores.get)

        # 2. Check the chosen model once on the test weeks
        before_test = df.iloc[:-TEST_WEEKS]
        baseline_error = mean_absolute_error(test["target"], test["this_week"])
        if best == BASELINE:
            predictions = test["this_week"]
        else:
            model = new_models()[best].fit(before_test[FEATURES], before_test["target"])
            predictions = model.predict(test[FEATURES])
        test_error = mean_absolute_error(test["target"], predictions)

        results.append({"category": category, "chosen_model": best,
                        "test_MAE": round(test_error, 2),
                        "baseline_MAE": round(baseline_error, 2)})

        # 3. Plot actual vs predicted (x = week being predicted)
        dates = test.index + pd.Timedelta(weeks=1)
        plt.figure(figsize=(10, 4))
        plt.plot(dates, test["target"], label="Actual")
        plt.plot(dates, predictions, label="Predicted")
        plt.title(f"{category}: {best}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"plot_{category}.png")
        plt.close()

        # 4. Refit on all data for the app (None means use the baseline)
        saved[category] = {
            "name": best,
            "model": None if best == BASELINE
            else new_models()[best].fit(df[FEATURES], df["target"]),
            "test_mae": test_error,
        }

    table = pd.DataFrame(results)
    table.to_csv("results.csv", index=False)
    joblib.dump(saved, "models.joblib")
    print("\n", table.to_string(index=False))


if __name__ == "__main__":
    main()
