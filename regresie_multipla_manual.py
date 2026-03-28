"""
Tema 1 - Regresie multipla (bivariata) - FARA built-in (varianta ca la curs)
Targets: Calories, TotalMinutesAsleep
Predictori perechi: cei mai corelati + alte perechi
Grad maxim: 3
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from mpl_toolkits.mplot3d import Axes3D
from time import perf_counter

# ── 1. Citire date ───────────────────────────────────────────────────────────
dataset = pd.read_csv('ml_fitbit.csv')
print("=" * 60)
print("REGRESIE MULTIPLA MANUAL")
print("=" * 60)

# ── 2. Constructia matricei A pentru 2 predictori ────────────────────────────
def build_A_multi(t1, t2, n):
    """
    Construieste matricea A pentru regresia multipla bivariata de grad n.
    Monoame: t1^(n-k) * t2^k, pentru k=0..n, pentru fiecare grad de la 0 la n.
    Structura: [1, t1, t2, t1^2, t1*t2, t2^2, ...]
    Optimizat cu relatia de recurenta: monom_k = monom_{k-1} * t2/t1
    """
    m = len(t1)
    t1 = t1.flatten()
    t2 = t2.flatten()

    cols = []
    cols.append(np.ones(m))  # grad 0

    for grad in range(1, n + 1):
        monom = t1 ** grad  # monom k=0: t1^grad
        cols.append(monom.copy())
        for k in range(1, grad + 1):
            # recurenta: monom_k = monom_{k-1} * t2 / t1
            # evitam impartirea la zero
            with np.errstate(divide='ignore', invalid='ignore'):
                monom = np.where(t1 != 0, monom * t2 / t1, t2 ** k)
            cols.append(monom.copy())

    return np.column_stack(cols)

def compute_metrics(b, b_pred, m):
    SSE  = np.sum((b - b_pred) ** 2)
    MSE  = SSE / m
    RMSE = np.sqrt(MSE)
    MAE  = np.mean(np.abs(b - b_pred))
    ss_tot = np.sum((b - np.mean(b)) ** 2)
    R2   = 1 - SSE / ss_tot
    return SSE, MSE, RMSE, MAE, R2

# ── 3. Functie regresie multipla manual ──────────────────────────────────────
def regresie_multipla_manual(dataset, target_col, pred1_col, pred2_col, grad_max=3):
    print(f"\n{'='*60}")
    print(f"REGRESIE MULTIPLA MANUAL | Target: {target_col}")
    print(f"Predictori: {pred1_col}, {pred2_col}")
    print(f"{'='*60}")

    b  = dataset[target_col].to_numpy()
    t1 = dataset[pred1_col].to_numpy().reshape(-1, 1)
    t2 = dataset[pred2_col].to_numpy().reshape(-1, 1)
    m  = len(b)

    # Puncte test (grila 2D)
    t1_test = np.linspace(t1.min(), t1.max(), 30).reshape(-1, 1)
    t2_test = np.linspace(t2.min(), t2.max(), 30).reshape(-1, 1)
    T1, T2  = np.meshgrid(t1_test.flatten(), t2_test.flatten())
    t1_test_flat = T1.flatten().reshape(-1, 1)
    t2_test_flat = T2.flatten().reshape(-1, 1)

    rezultate = []
    start_total = perf_counter()

    for n in range(1, grad_max + 1):
        start = perf_counter()

        A       = build_A_multi(t1, t2, n)
        x       = np.linalg.lstsq(A, b, rcond=None)[0]
        b_pred  = A @ x

        A_test      = build_A_multi(t1_test_flat, t2_test_flat, n)
        b_pred_test = A_test @ x

        durata = perf_counter() - start

        SSE, MSE, RMSE, MAE, R2 = compute_metrics(b, b_pred, m)
        rezultate.append((n, SSE, MSE, RMSE, MAE, R2, durata))
        print(f"  Grad {n}: R2={R2:.4f}  SSE={SSE:.2f}  MSE={MSE:.2f}  "
              f"RMSE={RMSE:.2f}  MAE={MAE:.2f}  timp={durata*1000:.3f}ms")

    durata_totala = perf_counter() - start_total
    print(f"\n  Timp total (grad 1-{grad_max}): {durata_totala*1000:.3f} ms")

    # ── Grafice 3D suprafete ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle(f"Regresie multipla manual | {target_col} ~ {pred1_col} + {pred2_col}", fontsize=12)

    for idx, n in enumerate(range(1, grad_max + 1)):
        A = build_A_multi(t1, t2, n)
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        A_test = build_A_multi(t1_test_flat, t2_test_flat, n)
        b_pred_test = (A_test @ x).reshape(T1.shape)
        b_pred = A @ x
        _, _, _, _, R2 = compute_metrics(b, b_pred, m)

        ax = fig.add_subplot(1, grad_max, idx + 1, projection='3d')
        ax.scatter(t1.flatten(), t2.flatten(), b, s=5, alpha=0.3, color='steelblue')
        ax.plot_surface(T1, T2, b_pred_test, alpha=0.6, cmap='hot')
        ax.set_title(f"Grad {n} | R²={R2:.4f}")
        ax.set_xlabel(pred1_col, fontsize=7)
        ax.set_ylabel(pred2_col, fontsize=7)
        ax.set_zlabel(target_col, fontsize=7)

    plt.tight_layout()
    fname = f"graf_multi_manual_{target_col}_{pred1_col}_{pred2_col}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Grafic salvat: {fname}")

    return rezultate

# ── 4. Rulare ─────────────────────────────────────────────────────────────────
# Calories - cei mai corelati 2 predictori
rez1 = regresie_multipla_manual(dataset, 'Calories', 'TotalSteps', 'TotalTimeInBed', grad_max=3)

# Calories - alti predictori (mai putin corelati)
rez2 = regresie_multipla_manual(dataset, 'Calories', 'SedentaryMinutes', 'TotalMinutesAsleep', grad_max=3)

# TotalMinutesAsleep - cei mai corelati 2 predictori
rez3 = regresie_multipla_manual(dataset, 'TotalMinutesAsleep', 'TotalTimeInBed', 'SedentaryMinutes', grad_max=3)

# TotalMinutesAsleep - alti predictori
rez4 = regresie_multipla_manual(dataset, 'TotalMinutesAsleep', 'TotalSteps', 'Calories', grad_max=3)

# ── 5. Tabel sumar ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABEL SUMAR - Calories ~ TotalSteps + TotalTimeInBed")
print(f"{'Grad':>5} {'R2':>8} {'SSE':>12} {'MSE':>10} {'RMSE':>8} {'MAE':>8} {'Timp(ms)':>10}")
for row in rez1:
    n, SSE, MSE, RMSE, MAE, R2, t_ = row
    print(f"{n:>5} {R2:>8.4f} {SSE:>12.2f} {MSE:>10.2f} {RMSE:>8.2f} {MAE:>8.2f} {t_*1000:>10.3f}")
