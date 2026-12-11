# Multi-Class Benchmark Classification Pipeline (Iris)

An end-to-end supervised multi-class classification pipeline built with Python and Scikit-Learn to benchmark linear and tree-based models on the Iris dataset.

## Project Overview & Architecture

The notebook (`task1_classification_pipeline.ipynb`) follows a modular machine learning workflow:

1. **Data Ingestion:** Loads the Iris dataset (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`, `species`) into a Pandas DataFrame.
2. **Exploratory Data Analysis (EDA):** Visualizes pairwise feature relationships and class separability across species using Seaborn pairplots.
3. **Preprocessing & Splitting:** Splits data using a stratified 80/20 train-test split (`test_size=0.20`, `random_state=42`) and normalizes features via `StandardScaler` fit strictly on the training set to prevent data leakage.
4. **Model Training:** Trains and compares two supervised classifiers:
   - `LogisticRegression` (`max_iter=200`, `random_state=42`)
   - `DecisionTreeClassifier` (`max_depth=3`, `random_state=42`)
5. **Evaluation & Visualization:** Generates precision, recall, F1-score, and accuracy reports, confusion matrix heatmaps, and 2D decision boundary visualizations across scaled `sepal_length` and `sepal_width`.

## Repository Structure

```text
├── task1_classification_pipeline.ipynb   # Complete Jupyter Notebook with code, metrics, and charts
└── README.md                             # Project documentation, architecture, and setup guide

## Task 2: Real Estate Housing Price Prediction (Ridge & Lasso Regression)

Built a continuous regression pipeline (`task2_housing_regression.ipynb`) on the California Housing dataset (`median_house_value`) to compare regularized and unregularized linear models and analyze prediction errors.

- **Feature Engineering & EDA:** Created interaction/ratio features (such as rooms per household, bedrooms per room, population per household, and income-room interaction) and inspected feature correlations via a heatmap.
- **Preprocessing Pipeline:** Combined median imputation and `StandardScaler` for numerical features with most-frequent imputation and `OneHotEncoder` for categorical features inside a `ColumnTransformer` pipeline.
- **Model Tuning & Comparison:** Evaluated Ordinary Least Squares (OLS), `Ridge` (L2), and `Lasso` (L1) tuned with `GridSearchCV` using RMSE, MAE, and $R^2$.
- **Error Analysis:** Plotted predicted-vs.-actual scatter comparisons and residual distribution curves across models.
