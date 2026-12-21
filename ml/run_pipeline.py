from pathlib import Path
import subprocess
import sys


def run_step(name: str, cmd: list[str]) -> None:
    print(f"\n=== Étape : {name} ===")
    subprocess.run(cmd, check=True)



def check_metric_guard(metrics_path: str = "reports/artifacts/baseline_metrics.json", min_auc: float = 0.55) -> None:
    import json
    metrics_file = Path(metrics_path)
    if not metrics_file.exists():
        raise FileNotFoundError(f'Métriques introuvables : {metrics_path}')
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    auc = float(data["val_roc_auc"])
    print(f"Garde-fou ROC-AUC : {auc:.4f} (seuil >= {min_auc:.2f})")
    if auc < min_auc:
        raise RuntimeError(f"Régression détectée : val_roc_auc={auc:.4f} < {min_auc:.2f}")


def main() -> None:
    py = sys.executable
    run_step("1. Génération de l'échantillon", [py, "ml/make_sample.py"])
    run_step("2. Validation qualité des données", [py, "ml/validate_data.py"])
    run_step("3. Entraînement baseline + MLflow", [py, "ml/train.py"])
    check_metric_guard()
    print("\nPipeline terminé avec succès.")


if __name__ == "__main__":
    main()
