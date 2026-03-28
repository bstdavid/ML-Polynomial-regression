"""
Tema 1 - Regresie multipla (bivariata) - CU built-in (scikit-learn)
Targets: Calories, TotalMinutesAsleep
Grad maxim: 3
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns #heatmap ul
from time import perf_counter
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn import metrics

# ── 1. Citire date ───────────────────────────────────────────────────────────
dataset = pd.read_csv('ml_fitbit.csv')
print("=" * 60)
print("REGRESIE MULTIPLA SKLEARN")
print("=" * 60)

corr = dataset.corr()
print(f"Matrice de corelatie:\n{corr}")

# ── 2. Functie regresie multipla sklearn ─────────────────────────────────────
def regresie_multipla_sklearn(dataset, target_col, pred1_col, pred2_col, grad_max=3):
    print(f"\n{'='*60}")
    print(f"REGRESIE MULTIPLA SKLEARN | Target: {target_col}")
    print(f"Predictori: {pred1_col}, {pred2_col}")
    print(f"{'='*60}")

    b  = dataset[target_col].to_numpy()
    # Ambii predictori combinate intr-o matrice (m x 2)
    t  = dataset[[pred1_col, pred2_col]].to_numpy()
    m  = len(b)

    # Grila de test pentru suprafata 3D
    t1_range = np.linspace(t[:, 0].min(), t[:, 0].max(), 30)
    t2_range = np.linspace(t[:, 1].min(), t[:, 1].max(), 30)
    T1, T2   = np.meshgrid(t1_range, t2_range)
    t_test   = np.column_stack([T1.flatten(), T2.flatten()])

    rezultate = []
    start_total = perf_counter()

    for n in range(1, grad_max + 1):
        start = perf_counter()

        # PolynomialFeatures genereaza toate monoamele de grad <= n
        poly   = PolynomialFeatures(degree=n)
        t_poly = poly.fit_transform(t)

        lin = LinearRegression()
        lin.fit(t_poly, b)

        b_pred      = lin.predict(t_poly)
        b_pred_test = lin.predict(poly.fit_transform(t_test))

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

    # ── Grafice 3D ────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle(f"Regresie multipla sklearn | {target_col} ~ {pred1_col} + {pred2_col}", fontsize=12)

    for idx, n in enumerate(range(1, grad_max + 1)):
        poly   = PolynomialFeatures(degree=n)
        t_poly = poly.fit_transform(t)
        lin    = LinearRegression()
        lin.fit(t_poly, b)
        b_pred      = lin.predict(t_poly)
        b_pred_test = lin.predict(poly.fit_transform(t_test)).reshape(T1.shape)
        R2 = metrics.r2_score(b, b_pred)

        ax = fig.add_subplot(1, grad_max, idx + 1, projection='3d')
        ax.scatter(t[:, 0], t[:, 1], b, s=5, alpha=0.3, color='steelblue')
        ax.plot_surface(T1, T2, b_pred_test, alpha=0.6, cmap='hot')
        ax.set_title(f"Grad {n} | R²={R2:.4f}")
        ax.set_xlabel(pred1_col, fontsize=7)
        ax.set_ylabel(pred2_col, fontsize=7)
        ax.set_zlabel(target_col, fontsize=7)

    plt.tight_layout()
    fname = f"graf_multi_sklearn_{target_col}_{pred1_col}_{pred2_col}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Grafic salvat: {fname}")

    return rezultate

# ── 3. Rulare ─────────────────────────────────────────────────────────────────
# Calories - cei mai corelati 2 predictori
rez1 = regresie_multipla_sklearn(dataset, 'Calories', 'TotalSteps', 'TotalTimeInBed', grad_max=3)

# Calories - alti predictori (mai putin corelati)
rez2 = regresie_multipla_sklearn(dataset, 'Calories', 'SedentaryMinutes', 'TotalMinutesAsleep', grad_max=3)

# TotalMinutesAsleep - cei mai corelati 2 predictori
rez3 = regresie_multipla_sklearn(dataset, 'TotalMinutesAsleep', 'TotalTimeInBed', 'SedentaryMinutes', grad_max=3)

# TotalMinutesAsleep - alti predictori
rez4 = regresie_multipla_sklearn(dataset, 'TotalMinutesAsleep', 'TotalSteps', 'Calories', grad_max=3)

# ── 4. Tabel sumar ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABEL SUMAR - Calories ~ TotalSteps + TotalTimeInBed (sklearn)")
print(f"{'Grad':>5} {'R2':>8} {'SSE':>12} {'MSE':>10} {'RMSE':>8} {'MAE':>8} {'Timp(ms)':>10}")
for row in rez1:
    n, SSE, MSE, RMSE, MAE, R2, t_ = row
    print(f"{n:>5} {R2:>8.4f} {SSE:>12.2f} {MSE:>10.2f} {RMSE:>8.2f} {MAE:>8.2f} {t_*1000:>10.3f}")
