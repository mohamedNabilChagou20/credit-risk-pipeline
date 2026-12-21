import argparse
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/samples/home_credit_sample.csv")
    parser.add_argument("--out-json", default="reports/artifacts/data_quality_report.json")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    errors = []

    required_cols = {"SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "TARGET"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        errors.append(f"Colonnes manquantes: {missing_cols}")

    if "SK_ID_CURR" in df.columns:
        if df["SK_ID_CURR"].isna().any():
            errors.append("SK_ID_CURR contient des valeurs nulles")
        if df["SK_ID_CURR"].duplicated().any():
            errors.append("SK_ID_CURR contient des doublons")

    if "TARGET" in df.columns:
        bad_targets = set(df["TARGET"].dropna().unique()) - {0, 1}
        if bad_targets:
            errors.append(f"Valeurs TARGET invalides: {sorted(bad_targets)}")

    for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT"):
        if col in df.columns and (df[col] <= 0).any():
            errors.append(f"{col} contient des valeurs <= 0")

    report = {
        "input": args.input,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_rate_max": round(float(df.isna().mean().max()), 4),
        "target_rate": round(float(df["TARGET"].mean()), 4) if "TARGET" in df.columns else None,
        "passed": len(errors) == 0,
        "errors": errors,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
