# Data

Place `final_balanced_market_demand_dataset.csv` in this folder.

The dataset is a **simulated** collection of market-related data points for
small-business product launches. Columns:

| Column | Type | Description |
|---|---|---|
| `Date` | object | Date of the observation |
| `Product_Name` | object | Product identifier (e.g. "Scented Candle - Lavender Bliss") |
| `Marketing_Spend_EUR` | int | Marketing expenditure in euros |
| `Social_Media_Reach` | int | Unique users reached on social media |
| `Website_Visits` | int | Visits to the product website |
| `Promo_Active` | object | "Yes" / "No" promotion indicator |
| `Season` | object | Season label |
| `Customer_Rating` | float | Average customer rating (1.0 to 5.0) |
| `Units_Sold` | int | **Target variable**: units sold |

CSV files are git-ignored by default (see `.gitignore`). Remove the
`data/*.csv` line if you want to publish the dataset with the repository.
