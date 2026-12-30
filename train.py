"""Standalone training script for Experiment 10: Telco Customer Churn Prediction.

Downloads telco_churn.csv if missing, trains and tunes candidate models,
saves the best sklearn Pipeline to churn_model.pkl and metrics to model_info.json.
"""

import json
import os
import urllib.request

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
CSV_PATH = "telco_churn.csv"
MODEL_PATH = "churn_model.pkl"
INFO_PATH = "model_info.json"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
]
SELECTED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data() -> pd.DataFrame:
    if not os.path.exists(CSV_PATH):
        print(f"Downloading dataset to {CSV_PATH}...")
        urllib.request.urlretrieve(DATA_URL, CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    return df


def main() -> None:
    df = load_data()
    X = df[SELECTED_FEATURES]
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Logistic Regression": (
            Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
            {"model__C": [0.05, 0.2, 1.0, 5.0], "model__class_weight": [None, "balanced"]},
        ),
        "SVM (RBF)": (
            Pipeline([("preprocessor", preprocessor), ("model", SVC(kernel="rbf", probability=True, random_state=42))]),
            {"model__C": [0.5, 1.0, 2.0]},
        ),
        "Random Forest": (
            Pipeline([("preprocessor", preprocessor), ("model", RandomForestClassifier(random_state=42))]),
            {"model__n_estimators": [100, 150], "model__max_depth": [6, 8, 10]},
        ),
        "Gradient Boosting": (
            Pipeline([("preprocessor", preprocessor), ("model", GradientBoostingClassifier(random_state=42))]),
            {
                "model__n_estimators": [100, 150, 200],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
            },
        ),
        "XGBoost": (
            Pipeline([("preprocessor", preprocessor), ("model", XGBClassifier(eval_metric="logloss", random_state=42))]),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }

    best_score = -1.0
    best_name = ""
    best_pipeline = None
    best_params = {}

    print("Training and tuning candidate models (5-fold CV, metric=ROC-AUC)...")
    for name, (pipe, grid) in candidates.items():
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        print(f"  {name:<22} | Best CV ROC-AUC: {search.best_score_:.4f} | Params: {search.best_params_}")
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_name = f"{name} (Tuned)"
            best_pipeline = search.best_estimator_
            best_params = search.best_params_

    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": best_name,
        "dataset": CSV_PATH,
        "rows_used": int(len(df)),
        "features": SELECTED_FEATURES,
        "cv_roc_auc": round(float(best_score), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
        "best_params": {
            k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
            for k, v in best_params.items()
        },
    }

    joblib.dump(best_pipeline, MODEL_PATH)
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nSelected Final Model:", best_name)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved {MODEL_PATH} and {INFO_PATH} successfully.")


if __name__ == "__main__":
    main()
