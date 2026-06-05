import pandas as pd
import numpy as np
from mlflow.metrics import rmse
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

import mlflow
import mlflow.sklearn
import json
import os

FILE_PATH = "data/packaging_sales.csv"
TARGET_COL = "sales_per_unit"
DROP_COLS = ["batch_id", TARGET_COL]
NUMERIC_FEATURES = ["packaging_score", "units_sold", "return_rate_%", "consumer_rating"]
CATEGORICAL_FEATURES = ["category", "region", "shelf_position"]
RANDOM_STATE = 42


def load_data(filepath: str) -> pd.DataFrame:
    return pd.read_csv(filepath)


def explore(df: pd.DataFrame) -> None:
    print("--- shape ---")
    print(df.shape)
    print("\n--- dtypes ---")
    print(df.dtypes)
    print("\n--- describe ---")
    print(df.describe())
    print("\n--- nulls ---")
    print(df.isnull().sum().sort_values(ascending=False))
    print("\n--- nulls % ---")
    print(df.isnull().mean().sort_values(ascending=False))
    print("\n--- duplicates ---")
    print(df.duplicated().sum())
    print("\n--- target skew ---")
    print(df[TARGET_COL].skew())
    print("\n--- correlations ---")
    print(df.corr(numeric_only=True)[TARGET_COL].sort_values())
    print("\n--- features ---")
    corr = df['packaging_score'].corr(df['sales_per_unit'])
    slope = corr * (df['sales_per_unit'].std() / df['packaging_score'].std())
    print(slope)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df['category'] = df['category'].str.strip().str.lower()
    df = df[df['packaging_score'] >= 0]
    df = df[df['units_sold'] >= 0]
    df.loc[df['consumer_rating'] > 5, 'consumer_rating'] = None
    df = df.drop_duplicates()
    df = df.dropna(subset=['sales_per_unit'])

    df['return_rate_%'] = df['return_rate_%'].fillna(df['return_rate_%'].median())
    df['consumer_rating'] = df['consumer_rating'].fillna(df['consumer_rating'].median())

    print("\n--- df after cleaning ---")
    print(df.describe())

    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("category").cat.codes
    return df


def train(df: pd.DataFrame) -> RandomForestRegressor:
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train[NUMERIC_FEATURES] = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test[NUMERIC_FEATURES] = scaler.transform(X_test[NUMERIC_FEATURES])

    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n--- test set performance ---")
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, preds)), 2))
    print("MAE: ", round(mean_absolute_error(y_test, preds), 2))
    print("R2:  ", round(r2_score(y_test, preds), 3))

    scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print("CV R2 scores:", scores.round(3))
    print("Mean R2:", scores.mean().round(3))

    importances = pd.Series(model.feature_importances_, index=X.columns)
    print("\n--- feature importances ---")
    print(importances.sort_values(ascending=False))

    return model


def predict(df: pd.DataFrame, model: RandomForestRegressor) -> pd.DataFrame:
    return model.predict(df)

def log_model(model, X_test, y_test):
    mlflow.set_experiment('practice')

    with mlflow.start_run() as run:
        preds = model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # Log a small artifact: predictions vs actuals (first N rows)
        preds_df = pd.DataFrame({"y_true": y_test.reset_index(drop=True),
                                 "y_pred": np.round(preds, 4)})
        preds_path = "predictions.csv"
        preds_df.to_csv(preds_path, index=False)
        mlflow.log_artifact(preds_path)
        os.remove(preds_path)

        # Log the trained model (sklearn flavor)
        mlflow.sklearn.log_model(model, "model")

        run_id = run.info.run_id
        print(f"MLflow run saved. run_id={run_id}. To load: mlflow.sklearn.load_model('runs:/{run_id}/model')")
        return run_id

def register_model_mlflow(model, model_name, X_test, y_test):
    run_id = log_model(model, X_test, y_test)
    mlflow.register_model(f"runs:/{run_id}/model", model_name)
    print(f"Model registered in MLflow Model Registry under name: {model_name}")
    return run_id

if __name__ == "__main__":
    df = load_data(FILE_PATH)
    explore(df)
    df = clean(df)
    df = encode(df)
    model = train(df)

    X = df.drop(columns=DROP_COLS)
    y = df[TARGET_COL]

    preds = predict(X, model)
    print("\n--- predictions on full dataset ---")
    print("First 10 predictions:", preds[:10].round(2))
    print("Actual first 10 values:", y.head(10).values.round(2))
    print("Overall prediction RMSE:", round(np.sqrt(mean_squared_error(y, preds)), 2))