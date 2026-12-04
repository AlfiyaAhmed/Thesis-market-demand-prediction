# Market Demand Prediction for New Product Launches Using Machine Learning

**A Data-Driven Approach for Small Businesses**

Master's thesis (M.Sc.), Department of Tech and Software Engineering,
University of Europe for Applied Sciences, Potsdam. Submitted June 30, 2025.

- **Author:** Alfiya Ahmed Shakeel Ahmed
- **First supervisor:** Prof. Dr. Ifthikar Ahmed
- **Second supervisor:** Prof. Dr. Talha Ali Khan

## Overview

Small businesses launching new products usually have no historical sales data
and limited analytical resources. This project compares four regression models
for predicting `Units_Sold` from marketing and engagement features, and
identifies which features matter most.

| Research question | Focus |
|---|---|
| RQ1 | How well can ML models predict demand for new product launches? |
| RQ2 | Which algorithm performs best (MAE, MSE, RMSE, R²)? |
| RQ3 | Which features contribute most to prediction accuracy? |

## Methods

- **Data:** simulated dataset of market-related observations (see [`data/README.md`](data/README.md))
- **Feature engineering:** `Day_of_Week`, `Month`, `Quarter`, `Year` from `Date`
- **Preprocessing:** one-hot encoding (`Product_Name`, `Promo_Active`, `Season`) and standardisation of numerical features
- **Split:** 80/20 train/test, `random_state=42`
- **Models (default hyperparameters):** Linear Regression, Decision Tree, Random Forest, Gradient Boosting
- **Metrics:** MAE, MSE, RMSE, R²

## Key results

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression | 19.78 | 546.36 | 23.37 | -0.02 |
| Decision Tree | 24.76 | 941.43 | 30.68 | -0.76 |
| Random Forest | 19.67 | 546.08 | 23.37 | -0.02 |
| Gradient Boosting | 20.60 | 597.07 | 24.44 | -0.12 |

Marketing spend, website visits and social media reach were the most
influential features. All R² values are at or below zero, meaning no model
beat a simple mean prediction. See Chapters 5 to 7 of the thesis for discussion
and limitations.

## Repository structure

```
.
├── data/                # place the CSV here (git-ignored by default)
├── src/train_models.py  # full pipeline: preprocessing, training, evaluation, plots
├── results/             # generated metrics table and figures
├── thesis/              # abstract (add the full PDF if you wish)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/<your-username>/thesis-market-demand-prediction.git
cd thesis-market-demand-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put final_balanced_market_demand_dataset.csv into data/
python src/train_models.py
```

Outputs are written to `results/`: `model_performance.csv`,
`actual_vs_predicted.png` and `feature_importance.png`.

## Limitations and future work

The data is synthetic, no hyperparameter tuning was done, and only four
standard regressors were used. Future work: grid/randomised search with
cross-validation, XGBoost/LightGBM, lag and interaction features, external
data, prediction intervals, and validation on real-world datasets.

## Citation

```
Ahmed, A. A. S. (2025). Market Demand Prediction for New Product Launches
Using Machine Learning Techniques: A Data-Driven Approach for Small
Businesses. M.Sc. thesis, University of Europe for Applied Sciences, Potsdam.
```

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)).
