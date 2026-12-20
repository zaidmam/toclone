# SF Airbnb Price Regression

Course project (AI & ML, section 2): predict the nightly `price` of San Francisco Airbnb listings from tabular listing data (a regression task).

**Notebook:** [`notebooks/sf_airbnb_price.ipynb`](notebooks/sf_airbnb_price.ipynb) holds the whole analysis: setup, loading, EDA, cleaning, feature engineering, train/test split, models, evaluation and conclusions.

## Dataset

Kaggle "San Francisco Airbnb open data" (by kabhishm), file `listings.csv` (7,535 listings, 18 columns). The data is not included in this repository. Download it from Kaggle and put `listings.csv` in `data/raw/`.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/sf_airbnb_price.ipynb
```

Then use **Restart & Run All**.

## Approach

- Cleaning: drop identifier and free-text columns, fill missing `reviews_per_month` for listings with no reviews, cap extreme `minimum_nights` values at 365.
- Features: days since last review, distance to downtown, multi-listing host flag.
- Split first, then preprocess: imputing, scaling and one-hot encoding are fitted inside a scikit-learn `Pipeline` on the training set only, to avoid data leakage.
- Models are compared with 5-fold cross-validation on the training set, starting from baselines and moving up to linear models and tree-based models. The test set is used once, at the end.

## Status

Notebook sections 1 to 9 are complete: setup, loading, EDA, cleaning, feature engineering, split, models (baselines, Linear/Ridge/Lasso, Decision Tree, Random Forest, Gradient Boosting, SVM, Voting, Stacking), learning curves, test-set evaluation and conclusions.

**Main result:** price is set almost entirely by `room_type`. A baseline that predicts the median price of each room type matches every ML model (test MAE about $48), and models trained on `room_type` alone score as well as (slightly better than) the same models with all features in cross-validation (Decision Tree 48.21 vs 48.34, Lasso 48.27 vs 48.43). So the remaining error looks like irreducible noise, and the data looks synthetic. The final model (Decision Tree) scores test MAE 48.12, RMSE 59.86, R² 0.701.

**Next step beyond this project:** try the same pipeline on a real Airbnb dataset such as Inside Airbnb.
