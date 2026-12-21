# Credit Risk Pipeline (Home Credit Default Risk)

Pipeline MLOps/DataOps local (budget 0 €) pour la **prédiction de la probabilité de défaut de paiement**.

> **Note :** les données actuelles (`data/samples/home_credit_sample.csv`) sont **synthétiques** et seront remplacées par les vrais CSV *Home Credit*.

## Commandes

- Activer l'environnement : `source .venv/bin/activate`
- Lancer le pipeline complet : `python3 ml/run_pipeline.py`
- Ouvrir MLflow : `mlflow ui --port 5000`

## Références

- Qualité : `reports/artifacts/data_quality_report.json` (500 lignes, 5 colonnes, `missing_rate_max: 0.0`, `target_rate: 0.238`, `passed: true`)
- Baseline : `reports/artifacts/baseline_metrics.json` (`val_roc_auc: 0.591`)
