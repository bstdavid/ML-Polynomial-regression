"""
Tema 1 - Regresie simpla (univariata) - FARA built-in (varianta ca la curs)
Targets: Calories, TotalMinutesAsleep
Predictori: alesi pe baza matricei de corelatie
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from time import perf_counter

# ── 1. Citire si explorare date ──────────────────────────────────────────────
dataset = pd.read_csv('ml_fitbit.csv')
print("=" * 60)
print("EXPLORARE DATE")
print("=" * 60)
print(f"Dimensiune dataset: {dataset.shape}")
print(f"\nValori lipsa:\n{dataset.isnull().sum()}")
print(f"\nStatistici descriptive:\n{dataset.describe()}")

# Matrice de corelatie
corr = dataset.corr()
print(f"\nMatrice de corelatie:\n{corr}")

# ── 2. Alegere predictori pe baza corelatiei ─────────────────────────────────
# Calories: cel mai corelat -> TotalSteps (0.412), al 2-lea -> TotalTimeInBed (-0.133)
# TotalMinutesAsleep: cel mai corelat -> TotalTimeInBed (0.930), al 2-lea -> SedentaryMinutes (-0.599)
print("\n" + "=" * 60)
print("PREDICTORI ALESI (din matricea de corelatie):")
print("  Calories        -> predictor 1: TotalSteps,       predictor 2: TotalTimeInBed")
print("  TotalMinAsleep  -> predictor 1: TotalTimeInBed,   predictor 2: SedentaryMinutes")
print("=" * 60)

# ── 3. Functii ajutatoare─Construim matricea Vandermonde─────────────────────
def build_A(t, n):
    """Construieste matricea Vandermonde pentru gradul n (univariat)."""
    m = len(t)
    A = np.ones((m, n + 1))
    for j in range(1, n + 1):
        A[:, j] = t.flatten() ** j
    return A

def compute_metrics(b, b_pred, m):
    SSE  = np.sum((b - b_pred) ** 2)
    MSE  = SSE / m
    RMSE = np.sqrt(MSE)
    MAE  = np.mean(np.abs(b - b_pred))
    ss_tot = np.sum((b - np.mean(b)) ** 2) #--eroarea taranului
    R2   = 1 - SSE / ss_tot 
    return SSE, MSE, RMSE, MAE, R2

def regresie_simpla_manual(dataset, target_col, predictor_col, grad_max=8, label=""):
    """Ruleaza regresia simpla fara built-in pentru toate gradele 1..grad_max."""
    print(f"\n{'='*60}")
    print(f"REGRESIE SIMPLA MANUAL | Target: {target_col} | Predictor: {predictor_col}")
    print(f"{'='*60}")

    b = dataset[target_col].to_numpy()
    t = dataset[predictor_col].to_numpy()
    m = len(b)

    # Puncte test (sortate pentru grafic)
    t_test = np.linspace(t.min(), t.max(), 300)

    rezultate = []

    start_total = perf_counter()
    #inima codului
    for n in range(1, grad_max + 1):
        start = perf_counter()

        # Construire matrice A
        A = build_A(t, n)

        # Rezolvare sistem cu least squares: x = (A^T A)^-1 A^T b
        x = np.linalg.lstsq(A, b, rcond=None)[0]

        # Predictii pe dataset
        b_pred = A @ x

        # Predictii pe puncte test (pentru grafic)
        A_test = build_A(t_test, n)
        b_pred_test = A_test @ x

        durata = perf_counter() - start

        SSE, MSE, RMSE, MAE, R2 = compute_metrics(b, b_pred, m)
        rezultate.append((n, SSE, MSE, RMSE, MAE, R2, durata))

        print(f"  Grad {n}: R2={R2:.4f}  SSE={SSE:.2f}  MSE={MSE:.2f}  "
              f"RMSE={RMSE:.2f}  MAE={MAE:.2f}  timp={durata*1000:.3f}ms")

    durata_totala = perf_counter() - start_total
    print(f"\n  Timp total (grad 1-{grad_max}): {durata_totala*1000:.3f} ms")

    # ── Grafic: toate gradele suprapuse ──────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    fig.suptitle(f"Regresie simpla manual | {target_col} ~ {predictor_col}", fontsize=13)

    t_sorted_idx = np.argsort(t)
    t_sorted = t[t_sorted_idx]
    b_sorted = b[t_sorted_idx]

    for idx, n in enumerate(range(1, grad_max + 1)):
        A = build_A(t, n)
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        A_test = build_A(t_test, n)
        b_pred_test = A_test @ x

        _, _, _, _, R2 = compute_metrics(b, A @ x, m)

        ax = axes[idx]
        ax.scatter(t, b, s=10, alpha=0.4, color='steelblue', label='Date reale')
        ax.plot(t_test, b_pred_test, color='red', linewidth=2, label=f'Grad {n}')
        ax.set_title(f"Grad {n} | R²={R2:.4f}")
        ax.set_xlabel(predictor_col)
        ax.set_ylabel(target_col)
        ax.legend(fontsize=7)

    plt.tight_layout()
    fname = f"graf_simplu_manual_{target_col}_{predictor_col}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Grafic salvat: {fname}")

    return rezultate

# ── 4. Rulare pentru toate combinatiile ──────────────────────────────────────
rez1 = regresie_simpla_manual(dataset, 'Calories',           'TotalSteps',       grad_max=8)
rez2 = regresie_simpla_manual(dataset, 'Calories',           'TotalTimeInBed',   grad_max=8)
rez3 = regresie_simpla_manual(dataset, 'TotalMinutesAsleep', 'TotalTimeInBed',   grad_max=8)
rez4 = regresie_simpla_manual(dataset, 'TotalMinutesAsleep', 'SedentaryMinutes', grad_max=8)

# ── 5. Tabel sumar ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABEL SUMAR - Calories ~ TotalSteps")
print(f"{'Grad':>5} {'R2':>8} {'SSE':>12} {'MSE':>10} {'RMSE':>8} {'MAE':>8} {'Timp(ms)':>10}")
for row in rez1:
    n, SSE, MSE, RMSE, MAE, R2, t_ = row
    print(f"{n:>5} {R2:>8.4f} {SSE:>12.2f} {MSE:>10.2f} {RMSE:>8.2f} {MAE:>8.2f} {t_*1000:>10.3f}")
