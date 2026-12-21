import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestPipelineArtifacts(unittest.TestCase):
    def test_artifacts_exist_and_valid(self) -> None:
        quality_path = ROOT / "reports/artifacts/data_quality_report.json"
        metrics_path = ROOT / "reports/artifacts/baseline_metrics.json"

        self.assertTrue(quality_path.exists(), "data_quality_report.json manquant")
        self.assertTrue(metrics_path.exists(), "baseline_metrics.json manquant")

        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.assertTrue(quality.get("passed"), "Validation qualité non passée")
        self.assertGreaterEqual(float(metrics["val_roc_auc"]), 0.55)

    def test_validate_data_rejects_invalid_target(self) -> None:
        validator = ROOT / "ml/validate_data.py"
        if not validator.exists():
            self.skipTest("ml/validate_data.py absent")

        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            df = pd.DataFrame(
                {
                    "SK_ID_CURR": [1, 2, 3],
                    "TARGET": [0, 1, 2],
                    "AMT_INCOME_TOTAL": [1000.0, 2000.0, 3000.0],
                    "AMT_CREDIT": [5000.0, 6000.0, 7000.0],
                }
            )
            df.to_csv(bad_csv, index=False)

            proc = subprocess.run(
                [sys.executable, str(validator), "--input", str(bad_csv)],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and "unrecognized arguments" in proc.stderr:
                self.skipTest("validate_data.py n'accepte pas encore --input")
            self.assertNotEqual(proc.returncode, 0, "TARGET invalide aurait dû échouer")


if __name__ == "__main__":
    unittest.main()
