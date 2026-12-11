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
```

## Task 2: Real Estate Housing Price Prediction (Ridge & Lasso Regression)

Built a continuous regression pipeline (`task2_housing_regression.ipynb`) using the housing dataset (`median_house_value`) to compare regularized and unregularized linear models and evaluate prediction errors.

- **Feature Engineering & EDA:** Created interaction and ratio features and inspected feature correlations using a heatmap.
- **Preprocessing Pipeline:** Applied median imputation and `StandardScaler` to numeric features and most-frequent imputation with `OneHotEncoder` to categorical features inside a `ColumnTransformer`.
- **Model Tuning & Comparison:** Evaluated OLS (`LinearRegression`), `Ridge` (L2), and `Lasso` (L1) tuned with `GridSearchCV` using RMSE, MAE, and R².
- **Residual Analysis:** Plotted predicted-vs.-actual scatter charts and residual distributions for each model.

## Task 3: Predictive Customer Churn Classifier (Random Forest & XGBoost)

Built a supervised churn classification pipeline (`task3_churn_classifier.ipynb`) on telecom customer records (`Churn`) to handle class imbalance, optimize ROC-AUC above 0.80, and identify key churn drivers.

- **Data Cleaning & Preprocessing:** Converted `TotalCharges` to numeric, handled missing values with imputation, standardized numeric features with `StandardScaler`, and encoded categorical attributes with `OneHotEncoder` inside a `ColumnTransformer`.
- **Class Imbalance & Modeling:** Addressed target imbalance using class weighting / `scale_pos_weight` and trained `RandomForestClassifier` and `XGBClassifier` with stratified cross-validation.
- **Evaluation & Feature Importance:** Plotted ROC-AUC curves (targeting >0.80 AUC) and confusion matrices alongside bar charts of the top 10 most influential features.
