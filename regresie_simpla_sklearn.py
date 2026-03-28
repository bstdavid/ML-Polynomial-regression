"""
Tema 1 - Regresie simpla (univariata) - CU built-in (scikit-learn)
Targets: Calories, TotalMinutesAsleep
Predictori: alesi pe baza matricei de corelatie
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns #heatmap
from time import perf_counter
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn import metrics

# ── 1. Citire date ───────────────────────────────────────────────────────────
dataset = pd.read_csv('ml_fitbit.csv')
print("=" * 60)
print("EXPLORARE DATE")
print("=" * 60)
print(f"Dimensiune: {dataset.shape}")
print(f"Valori lipsa:\n{dataset.isnull().sum()}")
print(f"\nStatistici:\n{dataset.describe()}")

corr = dataset.corr()
print(f"\nMatrice de corelatie:\n{corr}")

# ── 2. Heatmap corelatie ─────────────────────────────────────────────────────
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title("Heatmap matrice de corelatie")
plt.tight_layout()
plt.savefig("heatmap_corelatie.png", dpi=150)
plt.close()
print("Heatmap salvat: heatmap_corelatie.png")

# ── 3. Functie regresie simpla sklearn ───────────────────────────────────────
def regresie_simpla_sklearn(dataset, target_col, predictor_col, grad_max=8):
    """Regresia simpla cu PolynomialFeatures + LinearRegression pentru grad 1..grad_max."""
    print(f"\n{'='*60}")
    print(f"REGRESIE SIMPLA SKLEARN | Target: {target_col} | Predictor: {predictor_col}")
    print(f"{'='*60}")

    b = dataset[target_col].to_numpy()
    t = dataset[predictor_col].to_numpy().reshape(-1, 1)
    m = len(b)

    t_test = np.linspace(t.min(), t.max(), 300).reshape(-1, 1)

    rezultate = []

    start_total = perf_counter()

    for n in range(1, grad_max + 1):
        start = perf_counter()

        # Construire matrice cu monoame
        poly = PolynomialFeatures(degree=n)
        t_poly = poly.fit_transform(t)

        # Antrenare model
        lin = LinearRegression()
        lin.fit(t_poly, b)

        # Predictii pe dataset (pentru metrici)
        b_pred = lin.predict(t_poly)

        # Predictii pe puncte test (pentru grafic)
        t_test_poly = poly.fit_transform(t_test)
        b_pred_test = lin.predict(t_test_poly)

        durata = perf_counter() - start

        SSE  = metrics.mean_squared_error(b, b_pred) * m
        MSE  = metrics.mean_squared_error(b, b_pred)
        RMSE = np.sqrt(MSE)
        MAE  = metrics.mean_absolute_error(b, b_pred)
        R2   = metrics.r2_score(b, b_pred)

        rezultate.append((n, SSE, MSE, RMSE, MAE, R2, durata))
        print(f"  Grad {n}: R2={R2:.4f}  SSE={SSE:.2f}  MSE={MSE:.2f}  "
              f"RMSE={RMSE:.2f}  MAE={MAE:.2f}  timp={durata*1000:.3f}ms")

    durata_totala = perf_counter() - start_total
    print(f"\n  Timp total (grad 1-{grad_max}): {durata_totala*1000:.3f} ms")

    # ── Grafice ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    fig.suptitle(f"Regresie simpla sklearn | {target_col} ~ {predictor_col}", fontsize=13)

    for idx, n in enumerate(range(1, grad_max + 1)):
        poly = PolynomialFeatures(degree=n)
        t_poly = poly.fit_transform(t)
        lin = LinearRegression()
        lin.fit(t_poly, b)
        b_pred_test = lin.predict(poly.fit_transform(t_test))
        b_pred = lin.predict(t_poly)
        R2 = metrics.r2_score(b, b_pred)

        ax = axes[idx]
        ax.scatter(t, b, s=10, alpha=0.4, color='steelblue', label='Date reale')
        ax.plot(t_test, b_pred_test, color='red', linewidth=2, label=f'Grad {n}')
        ax.set_title(f"Grad {n} | R²={R2:.4f}")
        ax.set_xlabel(predictor_col)
        ax.set_ylabel(target_col)
        ax.legend(fontsize=7)

    plt.tight_layout()
    fname = f"graf_simplu_sklearn_{target_col}_{predictor_col}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Grafic salvat: {fname}")

    return rezultate

# ── 4. Rulare toate combinatiile ─────────────────────────────────────────────
rez1 = regresie_simpla_sklearn(dataset, 'Calories',           'TotalSteps',       grad_max=8)
rez2 = regresie_simpla_sklearn(dataset, 'Calories',           'TotalTimeInBed',   grad_max=8)
rez3 = regresie_simpla_sklearn(dataset, 'TotalMinutesAsleep', 'TotalTimeInBed',   grad_max=8)
rez4 = regresie_simpla_sklearn(dataset, 'TotalMinutesAsleep', 'SedentaryMinutes', grad_max=8)

# ── 5. Tabel sumar ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABEL SUMAR - Calories ~ TotalSteps (sklearn)")
print(f"{'Grad':>5} {'R2':>8} {'SSE':>12} {'MSE':>10} {'RMSE':>8} {'MAE':>8} {'Timp(ms)':>10}")
for row in rez1:
    n, SSE, MSE, RMSE, MAE, R2, t_ = row
    print(f"{n:>5} {R2:>8.4f} {SSE:>12.2f} {MSE:>10.2f} {RMSE:>8.2f} {MAE:>8.2f} {t_*1000:>10.3f}")
