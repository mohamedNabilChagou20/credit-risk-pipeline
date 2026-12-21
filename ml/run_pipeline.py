import subprocess
import sys


def run_step(name: str, cmd: list[str]) -> None:
    print(f"\n=== Étape : {name} ===")
    subprocess.run(cmd, check=True)


def main() -> None:
    py = sys.executable
    run_step("1. Génération de l'échantillon", [py, "ml/make_sample.py"])
    run_step("2. Validation qualité des données", [py, "ml/validate_data.py"])
    run_step("3. Entraînement baseline + MLflow", [py, "ml/train.py"])
    print("\nPipeline terminé avec succès.")


if __name__ == "__main__":
    main()
