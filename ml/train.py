import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/samples/home_credit_sample.csv")
    parser.add_argument("--target", default="TARGET")
    parser.add_argument("--experiment", default="home_credit_default_risk")
    parser.add_argument("--out-json", default="reports/artifacts/baseline_metrics.json")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = df.copy()
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1.0)

    # Gouvernance : on exclut l'identifiant (SK_ID_CURR), la cible et les colonnes non numériques brutes
    exclude_cols = {args.target, "SK_ID_CURR", "CODE_GENDER"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    num_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        df[num_cols],
        df[args.target],
        test_size=0.2,
        random_state=42,
        stratify=df[args.target],
    )

    clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run() as run:
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)[:, 1]
        auc = float(roc_auc_score(y_val, val_probs))

        mlflow.log_param("n_features", len(num_cols))
        mlflow.log_param("features", ",".join(num_cols))
        mlflow.log_metric("val_roc_auc", auc)
        mlflow.sklearn.log_model(clf, name="model")

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": run.info.run_id,
            "val_roc_auc": round(auc, 4),
            "n_rows": len(df),
            "n_features": len(num_cols),
            "features": num_cols,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
