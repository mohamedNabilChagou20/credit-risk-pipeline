import argparse
import json
import numpy as np
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/samples/home_credit_sample.csv")
OUT_PATH = Path("reports/artifacts/baseline_metrics.json")
FEATURES = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "CREDIT_TO_INCOME"]


def main() -> None:
    parser = argparse.ArgumentParser(description='Train baseline credit risk model')
    parser.add_argument('--input', default=str(DATA_PATH), help='Input CSV path')
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    if "CREDIT_TO_INCOME" not in df.columns and {"AMT_INCOME_TOTAL", "AMT_CREDIT"}.issubset(df.columns):
        income = pd.to_numeric(df["AMT_INCOME_TOTAL"], errors="coerce")
        credit = pd.to_numeric(df["AMT_CREDIT"], errors="coerce")
        df["CREDIT_TO_INCOME"] = credit / income.replace(0, pd.NA)
    X = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    y = df["TARGET"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    mlflow.set_experiment("home_credit_baseline")
    with mlflow.start_run() as run:
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, val_probs))

        mlflow.log_param("model_type", "Pipeline(SimpleImputer, StandardScaler, LogisticRegression)")
        mlflow.log_param("n_rows", int(len(df)))
        mlflow.log_param("n_features", int(len(FEATURES)))
        mlflow.log_metric("val_roc_auc", auc)

        input_example = X_train.head(3).astype(float)
        mlflow.sklearn.log_model(model, name="model", input_example=input_example)

        payload = {
            "run_id": run.info.run_id,
            "val_roc_auc": round(auc, 4),
            "n_rows": int(len(df)),
            "n_features": len(FEATURES),
            "features": FEATURES,
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
