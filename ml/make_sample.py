from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 500

income = rng.lognormal(mean=11.5, sigma=0.5, size=n)
credit = income * rng.uniform(1.2, 4.5, size=n)
gender = rng.choice(["M", "F"], size=n, p=[0.45, 0.55])

# Probabilité de défaut simulée (simple, pour tester le pipeline)
logit = -2.2 + 0.35 * (credit / (income + 1.0)) + rng.normal(0, 0.6, size=n)
prob = 1 / (1 + np.exp(-logit))
target = rng.binomial(1, prob)

df = pd.DataFrame({
    "SK_ID_CURR": np.arange(100001, 100001 + n),
    "AMT_INCOME_TOTAL": np.round(income, 2),
    "AMT_CREDIT": np.round(credit, 2),
    "CODE_GENDER": gender,
    "TARGET": target,
})

out = Path("data/samples/home_credit_sample.csv")
df.to_csv(out, index=False)
print(f"Échantillon généré : {out} ({len(df)} lignes, taux de défaut={df['TARGET'].mean():.2%})")
