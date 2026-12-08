"""Data loading and features shared by train.py and app.py."""
import pandas as pd

CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
FEATURES = ["this_week", "last_week", "two_weeks_ago", "avg_4_weeks", "month"]

# If the first or last weeks are incomplete, set how many to remove
TRIM_START = 0
TRIM_END = 0


def load_data(path):
    data = pd.read_csv(path, parse_dates=["datum"]).set_index("datum").sort_index()
    return data.iloc[TRIM_START:len(data) - TRIM_END]


def make_features(sales):
    df = pd.DataFrame({
        "this_week": sales,
        "last_week": sales.shift(1),
        "two_weeks_ago": sales.shift(2),
        "avg_4_weeks": sales.rolling(4).mean(),
        "month": sales.index.month,
    })
    df["target"] = sales.shift(-1)  # next week's sales
    return df
