#!/usr/bin/env python3
"""
Benchmark mémoire et performance : TBT vs DBD vs DBD-streaming
==============================================================
Trois variantes comparées :
  TBT           : matrice Z complète P×3N pré-allouée
  DBD           : identique à simulate_dbd() (stocke Z_full pour analyse)
  DBD-streaming : variante sans stockage de Z_full (mémoire minimale)

Usage
-----
    python benchmark.py --N 10 --P 1024 --D 15
    python benchmark.py --N 30 --P 16384 --D 30 --runs 3
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import Sobol

from three_factor_gaussian import (
    ModelParams, SimParams,
    simulate_tbt, simulate_dbd,
    _sobol_normals, _ou_exact,
)


# =============================================================================
# Variante DBD sans stockage de Z_full (mémoire optimale)
# =============================================================================

def simulate_dbd_streaming(model: ModelParams,
                            sim:   SimParams) -> np.ndarray:
    """
    DBD minimal : génère les aléas MT à la volée, ne stocke jamais Z_full.

    Empreinte mémoire structurelle :
        Z_sobol  : P × D  × 8 octets
        paths    : P × N  × 3 × 8 octets
        x        : P × 3  × 8 octets  (état courant)
        z_raw    : P × 3  × 8 octets  (tampon par date, réutilisé)
        ──────────────────────────────
        Total    ≈ (8D + 24N + 24) × P octets

    vs TBT : (8×3N + 8×3N + 24N) × P = (48N + 24N) × P = 72N × P octets

    Retourne uniquement paths (P × N × 3).
    """
    N         = len(sim.dates)
    total_dim = 3 * N
    dt        = np.diff(np.concatenate([[0.0], sim.dates]))

    Z_sobol = _sobol_normals(sim.P, sim.D, sim.seed_sobol)
    rng     = np.random.default_rng(sim.seed_mt)

    paths = np.zeros((sim.P, N, 3))
    x     = np.zeros((sim.P, 3))

    for j in range(N):
        z_raw = np.empty((sim.P, 3))
        for i in range(3):
            col = j * 3 + i
            if col < sim.D:
                z_raw[:, i] = Z_sobol[:, col]
            else:
                z_raw[:, i] = rng.standard_normal(sim.P)

        z_corr = z_raw @ model.L.T
        for i in range(3):
            x[:, i] = _ou_exact(x[:, i], model.a[i],
                                 model.sigma[i], dt[j], z_corr[:, i])
        paths[:, j, :] = x

    return paths


# =============================================================================
# Analyse théorique de la mémoire
# =============================================================================

def theoretical_memory(P: int, N: int, D: int) -> dict:
    """
    Calcule l'empreinte mémoire théorique maximale (pic, en octets) de chaque
    variante.

    Hypothèses :
      - float64 : 8 octets par scalaire
      - numpy.concatenate crée une nouvelle copie → Z_sobol + Z_mt + Z coexistent

    TBT
    ---
    Allocations simultanées au pic (après concat, avant GC) :
        Z_sobol  : P × D
        Z_mt     : P × (3N-D)
        Z        : P × 3N   ← copie
        paths    : P × N × 3
        x        : P × 3

    DBD (avec Z_full)
    -----------------
        Z_sobol  : P × D
        Z_full   : P × 3N
        paths    : P × N × 3
        x        : P × 3
        z_raw    : P × 3    (réutilisé, négligeable)

    DBD-streaming (sans Z_full)
    ---------------------------
        Z_sobol  : P × D
        paths    : P × N × 3
        x        : P × 3
        z_raw    : P × 3    (réutilisé, négligeable)
    """
    f = 8  # float64

    # TBT : pic au moment de la concat
    tbt_peak = (
        P * D * f           # Z_sobol
        + P * (3*N-D) * f   # Z_mt
        + P * 3*N * f       # Z (nouvelle copie)
        + P * N * 3 * f     # paths
        + P * 3 * f         # x
    )

    # DBD avec Z_full
    dbd_peak = (
        P * D * f           # Z_sobol
        + P * 3*N * f       # Z_full
        + P * N * 3 * f     # paths
        + P * 3 * f         # x
        + P * 3 * f         # z_raw (tampon par date)
    )

    # DBD streaming (sans Z_full)
    dbd_stream_peak = (
        P * D * f           # Z_sobol
        + P * N * 3 * f     # paths
        + P * 3 * f         # x
        + P * 3 * f         # z_raw (tampon par date)
    )

    return {
        "TBT":           tbt_peak,
        "DBD":           dbd_peak,
        "DBD-streaming": dbd_stream_peak,
    }


# =============================================================================
# Mesure empirique (tracemalloc + perf_counter)
# =============================================================================

def measure(fn, *args, n_runs: int = 5) -> dict:
    """Mesure le temps moyen et le pic mémoire d'une fonction."""
    times    = []
    peak_mem = None

    for k in range(n_runs):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(t1 - t0)
        if k == 0:
            peak_mem = peak   # première mesure à chaud (sans cache JIT)

    return {
        "time_mean_ms": np.mean(times) * 1e3,
        "time_std_ms":  np.std(times)  * 1e3,
        "peak_mem_mb":  peak_mem / 1024**2,
    }


# =============================================================================
# Affichage
# =============================================================================

def print_memory_theory(P: int, N: int, D: int) -> None:
    theory = theoretical_memory(P, N, D)
    print("\n" + "─"*60)
    print(f"  MÉMOIRE THÉORIQUE (pic)  —  P={P}, N={N}, D={D}, 3N={3*N}")
    print("─"*60)
    print(f"  {'Mode':<20} {'Octets':>12} {'Mo':>8} {'Ratio/TBT':>12}")
    print("─"*60)
    tbt_bytes = theory["TBT"]
    for name, val in theory.items():
        ratio = val / tbt_bytes
        print(f"  {name:<20} {val:>12,} {val/1024**2:>8.2f} {ratio:>12.3f}")
    print("─"*60)

    # Décomposition TBT
    f = 8
    print(f"\n  Décomposition TBT (pic durant np.concatenate) :")
    print(f"    Z_sobol  P×D       = {P}×{D}×8     = {P*D*f/1024:>8.1f} Ko")
    print(f"    Z_mt     P×(3N-D)  = {P}×{3*N-D}×8  = {P*(3*N-D)*f/1024:>8.1f} Ko")
    print(f"    Z        P×3N      = {P}×{3*N}×8  = {P*3*N*f/1024:>8.1f} Ko  ← copie")
    print(f"    paths    P×N×3     = {P}×{N}×3×8  = {P*N*3*f/1024:>8.1f} Ko")
    print(f"    ─────────────────────────────────────────────")
    print(f"    Total              {theory['TBT']/1024**2:>8.2f} Mo")

    print(f"\n  Décomposition DBD-streaming (mémoire minimale) :")
    print(f"    Z_sobol  P×D       = {P}×{D}×8     = {P*D*f/1024:>8.1f} Ko")
    print(f"    paths    P×N×3     = {P}×{N}×3×8  = {P*N*3*f/1024:>8.1f} Ko")
    print(f"    z_raw    P×3       = {P}×3×8    = {P*3*f/1024:>8.1f} Ko  (réutilisé)")
    print(f"    ─────────────────────────────────────────────")
    print(f"    Total              {theory['DBD-streaming']/1024**2:>8.2f} Mo")


def print_benchmark(results: dict, theory: dict) -> None:
    print("\n" + "═"*70)
    print(f"  BENCHMARK EMPIRIQUE")
    print("═"*70)
    print(f"  {'Mode':<20} {'Temps moy (ms)':>16} {'±':>4} {'Pic mém (Mo)':>14} "
          f"{'Speedup':>9} {'Mem ratio':>10}")
    print("─"*70)

    ref_time = results["TBT"]["time_mean_ms"]
    ref_mem  = results["TBT"]["peak_mem_mb"]

    for name, r in results.items():
        speedup  = ref_time / r["time_mean_ms"]
        mem_ratio = r["peak_mem_mb"] / ref_mem
        print(f"  {name:<20} {r['time_mean_ms']:>16.2f} "
              f"{r['time_std_ms']:>4.1f} "
              f"{r['peak_mem_mb']:>14.2f} "
              f"{speedup:>9.3f}x "
              f"{mem_ratio:>10.3f}x")
    print("═"*70)

    # Comparaison mémoire théorique vs empirique
    print(f"\n  Mémoire : théorique vs empirique")
    print(f"  {'Mode':<20} {'Théo (Mo)':>12} {'Empi (Mo)':>12} {'Écart':>8}")
    print("─"*50)
    for name, r in results.items():
        theo = theory.get(name, 0) / 1024**2
        empi = r["peak_mem_mb"]
        diff = empi - theo
        print(f"  {name:<20} {theo:>12.2f} {empi:>12.2f} {diff:>+8.2f}")


def print_access_pattern(N: int, D: int) -> None:
    """Explication des patterns d'accès mémoire."""
    print("\n" + "─"*60)
    print("  PATTERNS D'ACCÈS MÉMOIRE (localité de cache)")
    print("─"*60)
    print(f"""
  TBT — matrice Z de taille P×3N (C-contiguous, row-major)
  ─────────────────────────────────────────────────────────
  Stockage :  [ chemin 0: dim0 dim1 dim2 dim3 … dim3N-1 ]
              [ chemin 1: dim0 dim1 dim2 dim3 … dim3N-1 ]
              …

  Accès pour date j : Z[:, j*3 : (j+1)*3]
    → saut de 3N×8 octets entre chaque chemin
    → STRIDED (non-contigu) : cache hostile pour grand P×3N
    → numpy génère une copie contiguë interne pour le matmul

  DBD-streaming — z_raw de taille P×3 (tampon par date)
  ──────────────────────────────────────────────────────
  À chaque date j :
    z_raw = [col_j*3, col_j*3+1, col_j*3+2] → P×3 contigu
    → accès séquentiel, tient dans L1/L2 cache
    → aucun striding : cache-friendly

  Conséquence :
    Pour P×3N petit (< L3 ≈ quelques Mo) : TBT comparable
    Pour P×3N grand (> L3 cache)         : DBD-streaming gagne
    Seuil typique (L3 = 8 Mo) :
      P × 3N > 8Mo/8o ≈ {8*1024**2 // 8:,} éléments
      Soit ex: P={8*1024**2 // 8 // (3*N):,} pour N={N}
""")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--N",    type=int, default=10)
    parser.add_argument("--P",    type=int, default=1024)
    parser.add_argument("--D",    type=int, default=None)
    parser.add_argument("--T",    type=float, default=10.0)
    parser.add_argument("--runs", type=int, default=5,
                        help="Nombre de répétitions pour la mesure de temps")
    args = parser.parse_args()

    N     = args.N
    P     = args.P
    dates = np.linspace(args.T / N, args.T, N)
    D     = args.D if args.D is not None else max(1, 3 * N // 2)

    rho = np.array([
        [1.0,  0.50, 0.20],
        [0.50, 1.0,  0.30],
        [0.20, 0.30, 1.0 ],
    ])
    model = ModelParams(a=[0.10, 0.30, 0.50],
                        sigma=[0.010, 0.008, 0.005],
                        rho=rho, r0=0.03)
    sim = SimParams(dates=dates, P=P, D=D)

    print(f"\nConfiguration : N={N}, P={P:,}, D={D}/{3*N} "
          f"(MT pour {3*N-D} dims), runs={args.runs}")
    print(f"Matrice Z (float64) : {P:,} × {3*N} = {P*3*N:,} éléments "
          f"= {P*3*N*8/1024**2:.2f} Mo")

    # ── Mémoire théorique ────────────────────────────────────────────────────
    theory = theoretical_memory(P, N, D)
    print_memory_theory(P, N, D)

    # ── Patterns d'accès ─────────────────────────────────────────────────────
    print_access_pattern(N, D)

    # ── Benchmark empirique ──────────────────────────────────────────────────
    print(f"\nMesure empirique ({args.runs} runs par mode)...")
    results = {
        "TBT":           measure(simulate_tbt,          model, sim, n_runs=args.runs),
        "DBD":           measure(simulate_dbd,           model, sim, n_runs=args.runs),
        "DBD-streaming": measure(simulate_dbd_streaming, model, sim, n_runs=args.runs),
    }
    print_benchmark(results, theory)

    # ── Scalabilité : plusieurs tailles ─────────────────────────────────────
    print("\n" + "═"*80)
    print("  SCALABILITÉ — temps (ms) en fonction de P  (N={N}, D={D})".format(N=N, D=D))
    print("═"*80)
    print(f"  {'P':>8} | {'TBT (ms)':>12} {'DBD (ms)':>12} {'DBD-stream (ms)':>16} "
          f"{'Z size (Mo)':>13}")
    print("─"*80)

    for P_test in [256, 512, 1024, 2048, 4096, 8192, 16384]:
        sim_t = SimParams(dates=dates, P=P_test, D=D)
        z_mb  = P_test * 3 * N * 8 / 1024**2
        r = {
            "TBT":           measure(simulate_tbt,          model, sim_t, n_runs=3),
            "DBD":           measure(simulate_dbd,           model, sim_t, n_runs=3),
            "DBD-streaming": measure(simulate_dbd_streaming, model, sim_t, n_runs=3),
        }
        print(f"  {P_test:>8,} | "
              f"{r['TBT']['time_mean_ms']:>12.2f} "
              f"{r['DBD']['time_mean_ms']:>12.2f} "
              f"{r['DBD-streaming']['time_mean_ms']:>16.2f} "
              f"{z_mb:>13.2f}")
    print("═"*80)


if __name__ == "__main__":
    main()
