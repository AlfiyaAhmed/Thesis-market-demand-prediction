"""
Market Demand Prediction for New Product Launches Using Machine Learning.

Reproduces the experimental pipeline of the thesis:
  1. load data, 2. engineer date features, 3. one-hot encode + standardise,
  4. 80/20 split (random_state=42), 5. mean baseline + four regressors
  (default hyperparameters), 6. MAE / MSE / RMSE / R2, 7. plots.

Usage:
    python src/train_models.py
    python src/train_models.py --data data/final_balanced_market_demand_dataset.csv --out results
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
CATEGORICAL = ["Product_Name", "Promo_Active", "Season"]
NUMERICAL = ["Marketing_Spend_EUR", "Social_Media_Reach", "Website_Visits",
             "Customer_Rating", "Day_of_Week", "Month", "Quarter", "Year"]


def load_and_engineer(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Day_of_Week"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Year"] = df["Date"].dt.year
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ],
        remainder="passthrough",
    )


def get_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def main(data_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_engineer(data_path)

    X = df.drop(["Date", "Units_Sold"], axis=1)
    y = df["Units_Sold"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    rows, fitted = [], {}

    # Baseline: always predict the training mean
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    rows.append({"Model": "Mean Baseline", **metrics(y_test, baseline.predict(X_test))})

    for name, model in get_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("regressor", model)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        rows.append({"Model": name, **metrics(y_test, pipe.predict(X_test))})

    results = pd.DataFrame(rows).round(2)
    print("\n", results.to_string(index=False))
    results.to_csv(out_dir / "model_performance.csv", index=False)

    # Best model by RMSE among the four regressors
    best = results[results["Model"] != "Mean Baseline"].sort_values("RMSE").iloc[0]["Model"]
    print(f"\nBest model by RMSE: {best}")

    # Actual vs predicted (title uses the actual best model name)
    y_pred = fitted[best].predict(X_test)
    plt.figure(figsize=(9, 5))
    plt.scatter(y_test, y_pred, alpha=0.6, s=15)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", label="Perfect Prediction Line")
    plt.xlabel("Actual Units Sold")
    plt.ylabel("Predicted Units Sold")
    plt.title(f"Actual vs. Predicted Units Sold ({best})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "actual_vs_predicted.png", dpi=200)
    plt.close()

    # Feature importance from the Random Forest
    rf = fitted["Random Forest"]
    names = rf.named_steps["preprocessor"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    imp = (pd.Series(rf.named_steps["regressor"].feature_importances_, index=names)
           .sort_values(ascending=False).head(15))
    plt.figure(figsize=(9, 6))
    sns.barplot(x=imp.values, y=imp.index, color="#3274a1")
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=200)
    plt.close()
    print(f"Outputs saved to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=Path("data/final_balanced_market_demand_dataset.csv"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    main(args.data, args.out)
