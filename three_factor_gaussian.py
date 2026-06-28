#!/usr/bin/env python3
"""
Three-Factor Gaussian Model (G3++) — Monte Carlo Simulation
============================================================
Compares two simulation orderings:
  TBT : Trajectory-By-Trajectory  (path-by-path, boucle externe sur p)
  DBD : Date-By-Date               (transposé,    boucle externe sur j)

Quasi-Monte Carlo : séquence de Sobol (dimension D, paramètre CLI)
complétée par Mersenne Twister pour les dimensions > D.

Contrainte clé
--------------
  • La matrice Sobol P×D est IDENTIQUE dans les deux modes (même graine).
  • Le Mersenne Twister utilise la même graine mais est appelé dans un
    ordre différent ⟹ les tirages MT se retrouvent affectés à des
    triplets (trajet, date, facteur) distincts.

Usage
-----
    python three_factor_gaussian.py --N 10 --P 1024 --D 15 --T 10
    python three_factor_gaussian.py --N 20 --P 4096 --D 30 --T 10 --no-plot
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")   # non-interactive backend pour sauvegarde fichier
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, kstest
from scipy.stats.qmc import Sobol


# =============================================================================
# Model parameters
# =============================================================================

@dataclass
class ModelParams:
    """
    3-factor Hull-White / G3++ model.

    r(t) = x1(t) + x2(t) + x3(t) + φ(t)

    with φ(t) = r0 (deterministic shift, constant for simplicity).

    dxi(t) = -ai xi(t) dt + σi dWi(t)
    dWi dWj = ρij dt
    """
    a:     np.ndarray   # mean-reversion speeds [a1, a2, a3]
    sigma: np.ndarray   # volatilities          [σ1, σ2, σ3]
    rho:   np.ndarray   # 3×3 correlation matrix
    r0:    float = 0.03  # initial short rate / deterministic shift

    def __post_init__(self) -> None:
        self.a     = np.asarray(self.a,     dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)
        self.rho   = np.asarray(self.rho,   dtype=float)
        # Cholesky factor for correlated normals: z_corr = L @ z_indep
        self.L = np.linalg.cholesky(self.rho)


# =============================================================================
# Simulation parameters
# =============================================================================

@dataclass
class SimParams:
    """
    Paramètres de simulation.

    Dimension totale = 3 * N.
    Les D premières dimensions sont couvertes par Sobol.
    Les (3N - D) suivantes sont tirées au Mersenne Twister.

    Mapping dimension → (date j, facteur i) : col = j*3 + i
      - les premières dates ont les meilleures propriétés QMC.
    """
    dates:      np.ndarray   # T(1) … T(N) en années
    P:          int           # nombre de trajectoires
    D:          int           # dimension Sobol (≤ 3*N)
    seed_sobol: int = 0
    seed_mt:    int = 42      # même graine pour TBT et DBD


# =============================================================================
# Internal helpers
# =============================================================================

def _sobol_normals(P: int, D: int, seed: int) -> np.ndarray:
    """
    Génère P×D normales standard via séquence de Sobol scramblée.
    Renvoie la MÊME matrice pour un même (P, D, seed).
    """
    sampler = Sobol(d=D, scramble=True, seed=seed)
    U = sampler.random(P)
    U = np.clip(U, 1e-10, 1.0 - 1e-10)   # évite ±inf dans ppf
    return norm.ppf(U)                     # P × D


def _ou_exact(x: np.ndarray, a: float, sigma: float,
              dt: float, z: np.ndarray) -> np.ndarray:
    """
    Pas exact du processus d'Ornstein-Uhlenbeck :

        x(t+dt) = x(t) · e^{-a·dt} + σ · √((1−e^{−2a·dt})/(2a)) · z

    Vectorisé : x peut être un scalaire ou un vecteur de taille P.
    """
    if a < 1e-12:                          # cas limite : mouvement brownien
        return x + sigma * np.sqrt(dt) * z
    decay = np.exp(-a * dt)
    std   = sigma * np.sqrt((1.0 - np.exp(-2.0 * a * dt)) / (2.0 * a))
    return x * decay + std * z


# =============================================================================
# TBT — Trajectory-By-Trajectory
# =============================================================================

def simulate_tbt(model: ModelParams,
                 sim:   SimParams) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulation trajectoire par trajectoire (TBT).

    Boucle externe : p = 0 … P-1   (trajectoires)
    Boucle interne : j = 0 … N-1   (dates)

    Construction de la matrice Z complète (P × 3N) :
      cols 0 … D-1   ← Sobol    (identique à DBD)
      cols D … 3N-1  ← MT tiré TRAJET PAR TRAJET
                        (rng appelé ligne par ligne ⟹ ordre ≠ DBD)

    Retourne
    --------
    paths : np.ndarray  P × N × 3   valeurs des facteurs x1,x2,x3
    Z     : np.ndarray  P × 3N      matrice des normales (Sobol + MT)
    """
    N         = len(sim.dates)
    total_dim = 3 * N
    dt        = np.diff(np.concatenate([[0.0], sim.dates]))

    Z_sobol = _sobol_normals(sim.P, sim.D, sim.seed_sobol)   # P × D

    rng = np.random.default_rng(sim.seed_mt)
    remaining = total_dim - sim.D
    if remaining > 0:
        # tiré d'un bloc (P × remaining) → même que appeler path-by-path
        Z_mt = rng.standard_normal((sim.P, remaining))
    else:
        Z_mt = np.empty((sim.P, 0))

    Z = np.concatenate([Z_sobol, Z_mt], axis=1)              # P × 3N

    paths = np.zeros((sim.P, N, 3))
    x     = np.zeros((sim.P, 3))

    for j in range(N):
        # Normales brutes pour la date j : P × 3
        z_raw  = Z[:, j*3 : (j+1)*3]
        # Corrélation : z_corr[p,:] = L @ z_raw[p,:]
        z_corr = z_raw @ model.L.T              # P × 3
        for i in range(3):
            x[:, i] = _ou_exact(x[:, i], model.a[i],
                                 model.sigma[i], dt[j], z_corr[:, i])
        paths[:, j, :] = x

    return paths, Z


# =============================================================================
# DBD — Date-By-Date
# =============================================================================

def simulate_dbd(model: ModelParams,
                 sim:   SimParams) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulation date par date (DBD) — approche transposée.

    Boucle externe : j = 0 … N-1   (dates)
    Boucle interne : p = 0 … P-1   (trajectoires, vectorisé)

    Même matrice Sobol que TBT (même graine, même mapping col ↔ (j,i)).
    MT tiré DATE PAR DATE :
      pour chaque colonne manquante (col ≥ D), on appelle rng une fois
      pour TOUTES les P trajectoires → ordre d'appel différent de TBT
      ⟹ les mêmes graines MT produisent des valeurs différentes par (p,j,i).

    Retourne
    --------
    paths : np.ndarray  P × N × 3
    Z     : np.ndarray  P × 3N   (reconstituée pour analyse)
    """
    N         = len(sim.dates)
    total_dim = 3 * N
    dt        = np.diff(np.concatenate([[0.0], sim.dates]))

    Z_sobol = _sobol_normals(sim.P, sim.D, sim.seed_sobol)   # identique TBT

    rng = np.random.default_rng(sim.seed_mt)                 # même graine

    paths = np.zeros((sim.P, N, 3))
    x     = np.zeros((sim.P, 3))
    Z_full = np.zeros((sim.P, total_dim))

    for j in range(N):
        z_raw = np.zeros((sim.P, 3))
        for i in range(3):
            col = j * 3 + i
            if col < sim.D:
                z_raw[:, i]     = Z_sobol[:, col]
                Z_full[:, col]  = Z_sobol[:, col]
            else:
                # MT : tous les P chemins en un seul appel (ordre ≠ TBT)
                col_draw        = rng.standard_normal(sim.P)
                z_raw[:, i]     = col_draw
                Z_full[:, col]  = col_draw

        z_corr = z_raw @ model.L.T
        for i in range(3):
            x[:, i] = _ou_exact(x[:, i], model.a[i],
                                 model.sigma[i], dt[j], z_corr[:, i])
        paths[:, j, :] = x

    return paths, Z_full


# =============================================================================
# Short rate & analytics
# =============================================================================

def short_rate(paths: np.ndarray, r0: float = 0.0) -> np.ndarray:
    """r(t) = x1(t) + x2(t) + x3(t) + r0.  Forme : P × N."""
    return paths.sum(axis=2) + r0


def analytical_mean(model: ModelParams, dates: np.ndarray) -> np.ndarray:
    """E[r(t)] = r0  (facteurs OU démarrent à 0, espérance = 0)."""
    return np.full(len(dates), model.r0)


def analytical_variance(model: ModelParams, dates: np.ndarray) -> np.ndarray:
    """
    Var[r(t)] = Σ_{i,j} ρ_{ij} σ_i σ_j · (1 − e^{−(a_i+a_j)t}) / (a_i+a_j)

    Correspond à l'intégrale ∫_0^t e^{−(a_i+a_j)(t−s)} ds.
    """
    var = np.zeros(len(dates))
    for k, t in enumerate(dates):
        for i in range(3):
            for j in range(3):
                aij = model.a[i] + model.a[j]
                if aij < 1e-12:
                    c = model.sigma[i] * model.sigma[j] * t
                else:
                    c = model.sigma[i] * model.sigma[j] * (1.0 - np.exp(-aij * t)) / aij
                var[k] += model.rho[i, j] * c
    return var


# =============================================================================
# Convergence study
# =============================================================================

def convergence_study(model:   ModelParams,
                      sim:     SimParams,
                      n_steps: int = 25) -> dict:
    """
    Calcule l'estimateur de la moyenne et l'erreur MC à T_N
    pour des sous-ensembles de taille croissante P_sub ⊆ {1..P}.

    Les sous-ensembles sont des PRÉFIXES (premiers P_sub chemins)
    ⟹ cohérent avec la propriété d'emboîtement de Sobol.
    """
    P_values = np.unique(
        np.round(np.logspace(1, np.log10(sim.P), n_steps)).astype(int)
    )
    P_values = P_values[P_values <= sim.P]

    # Simule une seule fois avec P complet
    paths_tbt, _ = simulate_tbt(model, sim)
    paths_dbd, _ = simulate_dbd(model, sim)

    r_tbt = short_rate(paths_tbt, model.r0)[:, -1]   # P valeurs à T_N
    r_dbd = short_rate(paths_dbd, model.r0)[:, -1]

    true_mean = float(model.r0)
    true_var  = float(analytical_variance(model, sim.dates)[-1])

    results: dict = {mode: {"P": [], "mean": [], "se": [], "var": [],
                            "bias": [], "bias2": [], "mse": [], "vrf": []}
                     for mode in ("TBT", "DBD")}

    for P_sub in P_values:
        for mode, r in (("TBT", r_tbt), ("DBD", r_dbd)):
            sub   = r[:P_sub]
            bias  = float(sub.mean()) - true_mean
            var_P = float(sub.var(ddof=1)) / P_sub
            mse   = bias**2 + var_P
            vrf   = (true_var / P_sub) / var_P if var_P > 1e-30 else np.inf
            results[mode]["P"].append(int(P_sub))
            results[mode]["mean"].append(float(sub.mean()))
            results[mode]["var"].append(float(sub.var(ddof=1)))
            results[mode]["se"].append(float(sub.std(ddof=1) / np.sqrt(P_sub)))
            results[mode]["bias"].append(bias)
            results[mode]["bias2"].append(bias**2)
            results[mode]["mse"].append(mse)
            results[mode]["vrf"].append(float(vrf))

    return results, r_tbt, r_dbd


# =============================================================================
# Output
# =============================================================================

def print_stats(model: ModelParams, sim: SimParams,
                paths_tbt: np.ndarray, paths_dbd: np.ndarray) -> None:
    """Tableau récapitulatif par date."""
    r_tbt      = short_rate(paths_tbt, model.r0)
    r_dbd      = short_rate(paths_dbd, model.r0)
    mean_anal  = analytical_mean(model, sim.dates)
    var_anal   = analytical_variance(model, sim.dates)

    print("\n" + "="*80)
    print(f"{'Date':>6} | {'Mean_TBT':>10} {'Mean_DBD':>10} {'Mean_Anal':>10} "
          f"| {'Std_TBT':>9} {'Std_DBD':>9} {'Std_Anal':>9}")
    print("-"*80)
    for j, t in enumerate(sim.dates):
        print(f"{t:6.2f} | "
              f"{r_tbt[:, j].mean():10.6f} "
              f"{r_dbd[:, j].mean():10.6f} "
              f"{mean_anal[j]:10.6f} | "
              f"{r_tbt[:, j].std():9.6f} "
              f"{r_dbd[:, j].std():9.6f} "
              f"{np.sqrt(var_anal[j]):9.6f}")
    print("="*80)

    corr = float(np.corrcoef(r_tbt[:, -1], r_dbd[:, -1])[0, 1])
    print(f"\nConfiguration : N={len(sim.dates)}, P={sim.P}, "
          f"D={sim.D}/{3*len(sim.dates)} (Sobol/total)")
    print(f"Corrélation TBT vs DBD à T_N : {corr:.6f}")
    print(f"|Mean_TBT − Mean_DBD| à T_N  : "
          f"{abs(r_tbt[:,-1].mean() - r_dbd[:,-1].mean()):.2e}")


def print_z_comparison(Z_tbt: np.ndarray, Z_dbd: np.ndarray,
                        D: int, N: int) -> None:
    """Vérifie que la partie Sobol est identique et que la partie MT diffère."""
    sobol_equal = np.allclose(Z_tbt[:, :D], Z_dbd[:, :D])
    mt_equal    = np.allclose(Z_tbt[:, D:], Z_dbd[:, D:]) if D < 3*N else True
    print(f"\nMatrice Z — partie Sobol identique : {sobol_equal}")
    if D < 3 * N:
        diff_mt = np.abs(Z_tbt[:, D:] - Z_dbd[:, D:]).mean()
        print(f"Partie MT   identique              : {mt_equal}  "
              f"(diff moyenne = {diff_mt:.4f})")
    else:
        print("Pas de partie MT (D = 3*N) : les deux modes sont rigoureusement identiques.")


def print_convergence(conv: dict) -> None:
    """Tableau de convergence."""
    print("\nConvergence de la moyenne à T_N (erreur MC = σ/√P) :")
    print(f"{'P':>8} | {'TBT_mean':>12} {'TBT_se':>10} | {'DBD_mean':>12} {'DBD_se':>10}")
    print("-"*60)
    for k in range(len(conv["TBT"]["P"])):
        print(f"{conv['TBT']['P'][k]:8d} | "
              f"{conv['TBT']['mean'][k]:12.6f} {conv['TBT']['se'][k]:10.2e} | "
              f"{conv['DBD']['mean'][k]:12.6f} {conv['DBD']['se'][k]:10.2e}")


# =============================================================================
# Analyse rigoureuse
# =============================================================================

def rigorous_analysis(model:      ModelParams,
                      sim:        SimParams,
                      conv:       dict,
                      r_tbt_last: np.ndarray,
                      r_dbd_last: np.ndarray,
                      n_boot:     int = 500,
                      boot_seed:  int = 123) -> dict:
    """
    4 tests statistiques pour comparer TBT et DBD :
      1. Pente log-log α  (SE ∝ P^{-α}, idéal MC = 0.5)
      2. Décomposition MSE = Biais² + Var/P  (extrait du conv)
      3. Test KS vs loi analytique N(μ, σ²) à T_N
      4. Bootstrap IC 95% sur ratio SE_TBT / SE_DBD

    Retourne un dict `ra` structuré.
    """
    ra: dict = {}

    # ── Test 1 : pente log-log ────────────────────────────────────────────────
    alpha, r2_fit = {}, {}
    for mode in ("TBT", "DBD"):
        P_arr  = np.array(conv[mode]["P"],  dtype=float)
        se_arr = np.array(conv[mode]["se"], dtype=float)
        mask   = se_arr > 1e-15
        if mask.sum() >= 3:
            lp = np.log(P_arr[mask])
            ls = np.log(se_arr[mask])
            coeffs  = np.polyfit(lp, ls, 1)
            alpha[mode] = -float(coeffs[0])
            fitted  = np.polyval(coeffs, lp)
            ss_res  = float(np.sum((ls - fitted) ** 2))
            ss_tot  = float(np.sum((ls - ls.mean()) ** 2))
            r2_fit[mode] = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 0.0
        else:
            alpha[mode]  = np.nan
            r2_fit[mode] = np.nan
    ra["alpha"]  = alpha
    ra["r2_fit"] = r2_fit

    # ── Test 2 : MSE (extraits du conv étendu) ───────────────────────────────
    ra["mse"]   = {m: np.array(conv[m]["mse"])   for m in ("TBT", "DBD")}
    ra["bias2"] = {m: np.array(conv[m]["bias2"]) for m in ("TBT", "DBD")}
    ra["vrf"]   = {m: np.array(conv[m]["vrf"])   for m in ("TBT", "DBD")}

    # ── Test 3 : test KS ──────────────────────────────────────────────────────
    mu_anal  = float(model.r0)
    sig_anal = float(np.sqrt(analytical_variance(model, sim.dates)[-1]))
    cdf_anal = lambda x: norm.cdf(x, loc=mu_anal, scale=sig_anal)
    ks_t = kstest(r_tbt_last, cdf_anal)
    ks_d = kstest(r_dbd_last, cdf_anal)
    ra["ks"] = {
        "TBT": {"stat": float(ks_t.statistic), "pvalue": float(ks_t.pvalue)},
        "DBD": {"stat": float(ks_d.statistic), "pvalue": float(ks_d.pvalue)},
    }

    # ── Test 4 : bootstrap IC 95% sur ratio SE_TBT / SE_DBD ─────────────────
    P = len(r_tbt_last)
    se_tbt_obs = float(r_tbt_last.std(ddof=1) / np.sqrt(P))
    se_dbd_obs = float(r_dbd_last.std(ddof=1) / np.sqrt(P))
    obs_ratio  = se_tbt_obs / se_dbd_obs if abs(se_dbd_obs) > 1e-15 else np.inf

    rng_b = np.random.default_rng(boot_seed)
    boot_ratios = []
    for _ in range(n_boot):
        idx   = rng_b.integers(0, P, size=P)
        se_t  = r_tbt_last[idx].std(ddof=1)
        se_d  = r_dbd_last[idx].std(ddof=1)
        if abs(se_d) > 1e-15:
            boot_ratios.append(se_t / se_d)

    boot_arr = np.array(boot_ratios)
    ci_lo, ci_hi = float(np.percentile(boot_arr, 2.5)), float(np.percentile(boot_arr, 97.5))
    ratio_sig = not (ci_lo <= 1.0 <= ci_hi)

    ra["bootstrap"] = {
        "observed_ratio": obs_ratio,
        "ci_lo":          ci_lo,
        "ci_hi":          ci_hi,
        "boot_ratios":    boot_arr,
        "n_boot":         len(boot_arr),
    }

    # ── Verdict ──────────────────────────────────────────────────────────────
    winner_slope = ("TBT" if alpha.get("TBT", 0) > alpha.get("DBD", 0) else "DBD"
                    ) if not (np.isnan(alpha.get("TBT", np.nan))
                              or np.isnan(alpha.get("DBD", np.nan))) else "N/A"
    winner_ks    = "TBT" if ra["ks"]["TBT"]["stat"] < ra["ks"]["DBD"]["stat"] else "DBD"
    winner_se    = "TBT" if se_tbt_obs < se_dbd_obs else "DBD"
    winner_mse   = ("TBT" if ra["mse"]["TBT"][-1] < ra["mse"]["DBD"][-1] else "DBD")

    score = {"TBT": 0, "DBD": 0}
    for w in (winner_slope, winner_ks, winner_se, winner_mse):
        if w in score:
            score[w] += 1

    ra["verdict"] = {
        "winner_slope":  winner_slope,
        "winner_ks":     winner_ks,
        "winner_se":     winner_se,
        "winner_mse":    winner_mse,
        "ratio_sig":     ratio_sig,
        "score":         score,
        "alpha_tbt":     alpha.get("TBT", np.nan),
        "alpha_dbd":     alpha.get("DBD", np.nan),
        "rmse_tbt":      float(np.sqrt(ra["mse"]["TBT"][-1])),
        "rmse_dbd":      float(np.sqrt(ra["mse"]["DBD"][-1])),
    }
    return ra


def print_rigorous_verdict(ra: dict) -> None:
    """Affiche le verdict des 4 tests dans une boîte Unicode."""
    v   = ra["verdict"]
    b   = ra["bootstrap"]
    ks  = ra["ks"]
    W   = 78
    sep = "╠" + "═" * (W - 2) + "╣"

    def line(txt=""):
        pad = W - 4 - len(txt)
        print(f"║  {txt}{' ' * pad}  ║")

    print("╔" + "═" * (W - 2) + "╗")
    print(f"║{'  ANALYSE RIGOUREUSE TBT vs DBD — VERDICT STATISTIQUE':^{W-2}}║")
    print(sep)
    line(f"Test 1 — Pente log-log  SE(P) ∝ P^(-α)")
    line(f"  α_TBT = {v['alpha_tbt']:.4f}   α_DBD = {v['alpha_dbd']:.4f}   Référence MC pur = 0.5000")
    winner_lbl = f"{v['winner_slope']} a la pente la plus proche de 0.5" if v['winner_slope'] != "N/A" else "N/A"
    line(f"  ► {winner_lbl}")
    print(sep)
    line(f"Test 2 — MSE = Biais² + Var/P  (à P_max)")
    line(f"  RMSE_TBT = {v['rmse_tbt']:.4e}   RMSE_DBD = {v['rmse_dbd']:.4e}")
    line(f"  ► {v['winner_mse']} a le RMSE le plus faible")
    print(sep)
    line(f"Test 3 — Test KS vs N(μ_anal, σ²_anal) à T_N")
    line(f"  TBT : stat={ks['TBT']['stat']:.4f}, p={ks['TBT']['pvalue']:.4f}"
         + ("  ✓ ne rejette pas H0" if ks['TBT']['pvalue'] > 0.05 else "  ✗ rejette H0"))
    line(f"  DBD : stat={ks['DBD']['stat']:.4f}, p={ks['DBD']['pvalue']:.4f}"
         + ("  ✓ ne rejette pas H0" if ks['DBD']['pvalue'] > 0.05 else "  ✗ rejette H0"))
    line(f"  ► {v['winner_ks']} a la statistique KS la plus faible")
    print(sep)
    line(f"Test 4 — Bootstrap 95% IC sur ratio SE_TBT/SE_DBD  ({b['n_boot']} répliques)")
    line(f"  Ratio observé = {b['observed_ratio']:.4f}   "
         f"IC = [{b['ci_lo']:.4f}, {b['ci_hi']:.4f}]")
    sig_msg = ("IC n'inclut PAS 1.0 : avantage SIGNIFICATIF" if ra["verdict"]["ratio_sig"]
               else "IC inclut 1.0 : avantage NON significatif")
    line(f"  ► {sig_msg}")
    print(sep)
    score = v["score"]
    overall = max(score, key=score.get) if score["TBT"] != score["DBD"] else "Équivalent"
    line(f"CONCLUSION")
    line(f"  Tests TBT : {score['TBT']}/4    Tests DBD : {score['DBD']}/4")
    line(f"  ► Meilleure méthode : {overall}")
    sig_label = "différence statistiquement significative" if v["ratio_sig"] else "différence NON significative (bootstrap)"
    line(f"  ► {sig_label}")
    print("╚" + "═" * (W - 2) + "╝")


def plot_rigorous_analysis(model: ModelParams, sim: SimParams,
                           conv:  dict, ra: dict,
                           output: str = "rigorous_analysis.png") -> None:
    """4 subplots de comparaison rigoureuse TBT vs DBD."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Analyse Rigoureuse TBT vs DBD — 4 tests statistiques",
                 fontsize=13, fontweight="bold")

    colors = {"TBT": "steelblue", "DBD": "darkorange"}
    P_vals = {m: np.array(conv[m]["P"], dtype=float) for m in ("TBT", "DBD")}
    se_arr = {m: np.array(conv[m]["se"], dtype=float) for m in ("TBT", "DBD")}

    # ── [0,0] Log-log SE avec droites ajustées ────────────────────────────────
    ax = axes[0, 0]
    for mode in ("TBT", "DBD"):
        p  = P_vals[mode]
        se = se_arr[mode]
        ax.loglog(p, se, "o-", color=colors[mode], ms=4, lw=1.5,
                  label=f"{mode}  (α={ra['alpha'][mode]:.4f}, R²={ra['r2_fit'][mode]:.3f})")
        alpha_m = ra["alpha"][mode]
        if not np.isnan(alpha_m):
            c_fit = np.exp(np.log(se[0]) + alpha_m * np.log(p[0]))
            ax.loglog(p, c_fit * p[0]**alpha_m / p**alpha_m,
                      "--", color=colors[mode], lw=1, alpha=0.7)
    # référence 1/√P
    ax.loglog(P_vals["TBT"], se_arr["TBT"][0] * np.sqrt(P_vals["TBT"][0]) / np.sqrt(P_vals["TBT"]),
              "k:", lw=1.5, label="1/√P (MC pur, α=0.5)")
    ax.set_xlabel("P (chemins)"); ax.set_ylabel("Erreur MC (σ/√P)")
    ax.set_title("Test 1 — Pente log-log SE(P)")
    ax.legend(fontsize=8)

    # ── [0,1] Décomposition MSE ───────────────────────────────────────────────
    ax = axes[0, 1]
    for mode in ("TBT", "DBD"):
        p     = P_vals[mode]
        mse   = ra["mse"][mode]
        bias2 = ra["bias2"][mode]
        ax.loglog(p, mse,   "-",  color=colors[mode], lw=2,   label=f"MSE {mode}")
        ax.loglog(p, bias2, "--", color=colors[mode], lw=1.2, label=f"Biais² {mode}", alpha=0.7)
    ax.set_xlabel("P"); ax.set_ylabel("Erreur²")
    ax.set_title("Test 2 — Décomposition MSE = Biais² + Var/P")
    ax.legend(fontsize=8)

    # ── [1,0] Barres KS ───────────────────────────────────────────────────────
    ax = axes[1, 0]
    modes  = ["TBT", "DBD"]
    stats  = [ra["ks"][m]["stat"]   for m in modes]
    pvals  = [ra["ks"][m]["pvalue"] for m in modes]
    bars   = ax.bar(modes, stats, color=[colors[m] for m in modes], width=0.4, edgecolor="black")
    for bar, stat, pval in zip(bars, stats, pvals):
        bar.set_linewidth(2.5)
        bar.set_edgecolor("green" if pval > 0.05 else "red")
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"stat={stat:.4f}\np={pval:.4f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("Statistique KS")
    ax.set_title("Test 3 — KS vs N(μ_anal, σ²_anal) à T_N\n"
                 "(bordure verte = ne rejette pas H0 à 5%)")
    ax.set_ylim(0, max(stats) * 1.5)

    # ── [1,1] Violin bootstrap ────────────────────────────────────────────────
    ax = axes[1, 1]
    boot = ra["bootstrap"]
    parts = ax.violinplot([boot["boot_ratios"]], positions=[1],
                          showmeans=True, showmedians=False, showextrema=True)
    for pc in parts["bodies"]:
        pc.set_facecolor("mediumpurple"); pc.set_alpha(0.5)
    ax.axhline(boot["observed_ratio"], color="purple", lw=2,
               label=f"Ratio observé = {boot['observed_ratio']:.4f}")
    ax.axhline(boot["ci_lo"], color="purple", lw=1.5, ls="--",
               label=f"IC 95% [{boot['ci_lo']:.4f}, {boot['ci_hi']:.4f}]")
    ax.axhline(boot["ci_hi"], color="purple", lw=1.5, ls="--")
    ax.axhline(1.0, color="red", lw=2, ls=":",
               label="Ratio = 1.0 (équivalence)")
    ax.set_xticks([1]); ax.set_xticklabels(["Bootstrap"])
    ax.set_ylabel("SE_TBT / SE_DBD")
    ax.set_title(f"Test 4 — Bootstrap IC 95% sur ratio SE\n"
                 f"({'significatif' if boot['ci_lo'] > 1 or boot['ci_hi'] < 1 else 'non significatif'})")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Graphique d'analyse rigoureuse sauvegardé : {output}")


# =============================================================================
# Plots
# =============================================================================

def plot_results(model: ModelParams, sim: SimParams,
                 paths_tbt: np.ndarray, paths_dbd: np.ndarray,
                 conv: dict, r_tbt_last: np.ndarray, r_dbd_last: np.ndarray,
                 Z_tbt: np.ndarray, Z_dbd: np.ndarray) -> None:

    r_tbt      = short_rate(paths_tbt, model.r0)    # P × N
    r_dbd      = short_rate(paths_dbd, model.r0)
    mean_anal  = analytical_mean(model, sim.dates)
    var_anal   = analytical_variance(model, sim.dates)
    std_anal   = np.sqrt(var_anal)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(
        f"3-Factor Gaussian (G3++) — TBT vs DBD  "
        f"[N={len(sim.dates)}, P={sim.P}, D={sim.D}/{3*len(sim.dates)}]",
        fontsize=13, fontweight="bold"
    )

    n_show = min(80, sim.P)

    # ── Col 0 : trajectoires TBT ──────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(sim.dates, r_tbt[:n_show].T, alpha=0.25, lw=0.7, color="steelblue")
    ax.plot(sim.dates, r_tbt.mean(axis=0), "b-",  lw=2, label="MC mean")
    ax.plot(sim.dates, mean_anal,           "r--", lw=2, label="Analytical mean")
    ax.fill_between(sim.dates, mean_anal - std_anal, mean_anal + std_anal,
                    alpha=0.15, color="red", label="±1σ anal.")
    ax.set_title("TBT — trajectoires r(t)")
    ax.set_xlabel("Années"); ax.set_ylabel("r(t)")
    ax.legend(fontsize=8)

    # ── Col 1 : trajectoires DBD ──────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(sim.dates, r_dbd[:n_show].T, alpha=0.25, lw=0.7, color="darkorange")
    ax.plot(sim.dates, r_dbd.mean(axis=0), color="darkorange", lw=2, label="MC mean")
    ax.plot(sim.dates, mean_anal,           "r--",              lw=2, label="Analytical mean")
    ax.fill_between(sim.dates, mean_anal - std_anal, mean_anal + std_anal,
                    alpha=0.15, color="red")
    ax.set_title("DBD — trajectoires r(t)")
    ax.set_xlabel("Années"); ax.set_ylabel("r(t)")
    ax.legend(fontsize=8)

    # ── Col 2 : différence TBT − DBD ─────────────────────────────────────────
    ax = axes[0, 2]
    diff = r_tbt - r_dbd
    ax.plot(sim.dates, diff[:n_show].T, alpha=0.3, lw=0.7, color="purple")
    ax.plot(sim.dates, diff.mean(axis=0), "k-", lw=2, label="Diff moyenne")
    ax.axhline(0.0, color="red", ls="--")
    ax.set_title("Différence TBT − DBD (par chemin)")
    ax.set_xlabel("Années"); ax.set_ylabel("Δr(t)")
    ax.legend(fontsize=8)

    # ── Col 3 : scatter Z (partie MT seulement) ───────────────────────────────
    ax = axes[0, 3]
    if sim.D < 3 * len(sim.dates):
        ax.scatter(Z_tbt[:, sim.D], Z_dbd[:, sim.D],
                   alpha=0.3, s=8, color="purple")
        ax.set_xlabel("Z_TBT  (dim D, MT)")
        ax.set_ylabel("Z_DBD  (dim D, MT)")
        ax.set_title("Partie MT : TBT vs DBD\n(même graine, ordre différent)")
        # diagonale
        lim = max(abs(Z_tbt[:, sim.D]).max(), abs(Z_dbd[:, sim.D]).max())
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1, alpha=0.5)
    else:
        ax.text(0.5, 0.5, "D = 3N\npas de partie MT",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Partie MT")

    # ── Col 0 row 1 : convergence de la moyenne ───────────────────────────────
    ax = axes[1, 0]
    true_mean = float(model.r0)
    for mode, color in (("TBT", "steelblue"), ("DBD", "darkorange")):
        P_arr  = np.array(conv[mode]["P"])
        m_arr  = np.array(conv[mode]["mean"])
        se_arr = np.array(conv[mode]["se"])
        ax.plot(P_arr, m_arr, "-o", color=color, ms=4, lw=1.5, label=mode)
        ax.fill_between(P_arr, m_arr - se_arr, m_arr + se_arr, alpha=0.2, color=color)
    ax.axhline(true_mean, color="k", ls="--", lw=1.5, label=f"Vraie moyenne = {true_mean}")
    ax.set_xscale("log")
    ax.set_xlabel("P (chemins)"); ax.set_ylabel("Moyenne r(T_N)")
    ax.set_title("Convergence — Moyenne à T_N")
    ax.legend(fontsize=8)

    # ── Col 1 row 1 : erreur MC (log-log) ─────────────────────────────────────
    ax = axes[1, 1]
    for mode, color in (("TBT", "steelblue"), ("DBD", "darkorange")):
        P_arr  = np.array(conv[mode]["P"])
        se_arr = np.array(conv[mode]["se"])
        ax.plot(P_arr, se_arr, "-o", color=color, ms=4, lw=1.5, label=mode)
    # référence 1/√P
    P_ref = np.array(conv["TBT"]["P"])
    se0   = conv["TBT"]["se"][0]
    ax.plot(P_ref, se0 * np.sqrt(P_ref[0] / P_ref), "k--", lw=1.5, label="1/√P ref")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("P"); ax.set_ylabel("Erreur MC (σ/√P)")
    ax.set_title("Erreur MC log-log")
    ax.legend(fontsize=8)

    # ── Col 2 row 1 : convergence de la variance ──────────────────────────────
    ax = axes[1, 2]
    true_var = float(analytical_variance(model, sim.dates)[-1])
    for mode, color in (("TBT", "steelblue"), ("DBD", "darkorange")):
        P_arr  = np.array(conv[mode]["P"])
        v_arr  = np.array(conv[mode]["var"])
        ax.plot(P_arr, v_arr, "-o", color=color, ms=4, lw=1.5, label=mode)
    ax.axhline(true_var, color="k", ls="--", lw=1.5, label=f"Vraie variance = {true_var:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("P"); ax.set_ylabel("Variance r(T_N)")
    ax.set_title("Convergence — Variance à T_N")
    ax.legend(fontsize=8)

    # ── Col 3 row 1 : distribution à T_N ─────────────────────────────────────
    ax = axes[1, 3]
    ax.hist(r_tbt_last, bins=60, alpha=0.5, density=True,
            color="steelblue", label="TBT")
    ax.hist(r_dbd_last, bins=60, alpha=0.5, density=True,
            color="darkorange", label="DBD")
    mu  = true_mean
    std = float(np.sqrt(true_var))
    xg  = np.linspace(mu - 4*std, mu + 4*std, 400)
    from scipy.stats import norm as _norm
    ax.plot(xg, _norm.pdf(xg, mu, std), "k-", lw=2, label="Analytique N(μ,σ²)")
    ax.set_title(f"Distribution à T_N = {sim.dates[-1]:.1f} ans")
    ax.set_xlabel("r"); ax.legend(fontsize=8)

    plt.tight_layout()
    out = "results_tbt_vs_dbd.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nGraphiques sauvegardés dans {out}")


# =============================================================================
# CLI entry point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="3-Factor Gaussian MC : TBT vs DBD",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--N",   type=int,   default=10,
                        help="Nombre de dates de simulation")
    parser.add_argument("--P",   type=int,   default=1024,
                        help="Nombre de trajectoires (chemins)")
    parser.add_argument("--D",   type=int,   default=None,
                        help="Dimension Sobol (défaut : min(3N, 21201))")
    parser.add_argument("--T",   type=float, default=10.0,
                        help="Maturité finale en années")
    parser.add_argument("--seed_sobol", type=int, default=0,
                        help="Graine Sobol")
    parser.add_argument("--seed_mt",    type=int, default=42,
                        help="Graine Mersenne Twister (même pour TBT et DBD)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Désactive les graphiques")
    parser.add_argument("--excel", action="store_true",
                        help="Exporte les matrices dans un fichier Excel")
    parser.add_argument("--P_print", type=int, default=30,
                        help="Nombre de lignes à afficher dans Excel (défaut 30)")
    parser.add_argument("--excel_file", type=str,
                        default="simulation_tbt_vs_dbd.xlsx",
                        help="Nom du fichier Excel de sortie")
    args = parser.parse_args()

    N     = args.N
    P     = args.P
    dates = np.linspace(args.T / N, args.T, N)
    D     = args.D if args.D is not None else min(3 * N, 21201)

    # ── Paramètres du modèle ──────────────────────────────────────────────────
    rho = np.array([
        [1.0,  0.50,  0.20],
        [0.50, 1.0,   0.30],
        [0.20, 0.30,  1.0 ],
    ])
    model = ModelParams(
        a     = [0.10, 0.30, 0.50],
        sigma = [0.010, 0.008, 0.005],
        rho   = rho,
        r0    = 0.03,
    )
    sim = SimParams(
        dates      = dates,
        P          = P,
        D          = D,
        seed_sobol = args.seed_sobol,
        seed_mt    = args.seed_mt,
    )

    print("=" * 60)
    print("  Modèle Gaussien 3 Facteurs (G3++)")
    print("=" * 60)
    print(f"  N = {N} dates, T_N = {dates[-1]:.2f} ans")
    print(f"  P = {P} chemins")
    print(f"  D = {D} (Sobol) / {3*N} (total) — MT pour {max(0, 3*N-D)} dims")
    print(f"  a     = {model.a}")
    print(f"  sigma = {model.sigma}")
    print(f"  r0    = {model.r0}")
    print()

    print("Simulation TBT...")
    paths_tbt, Z_tbt = simulate_tbt(model, sim)

    print("Simulation DBD...")
    paths_dbd, Z_dbd = simulate_dbd(model, sim)

    print_stats(model, sim, paths_tbt, paths_dbd)
    print_z_comparison(Z_tbt, Z_dbd, D, N)

    print("\nÉtude de convergence...")
    conv, r_tbt_last, r_dbd_last = convergence_study(model, sim)
    print_convergence(conv)

    # ── Analyse de convergence : ratio erreur TBT/DBD ─────────────────────────
    se_tbt = np.array(conv["TBT"]["se"])
    se_dbd = np.array(conv["DBD"]["se"])
    ratio  = se_tbt / se_dbd
    print(f"\nRatio erreur MC TBT/DBD : min={ratio.min():.3f}, "
          f"max={ratio.max():.3f}, mean={ratio.mean():.3f}")
    winner = "TBT" if se_tbt[-1] < se_dbd[-1] else "DBD"
    print(f"Mode avec la plus petite erreur à P={P} : {winner}")

    print("\nAnalyse rigoureuse...")
    ra = rigorous_analysis(model, sim, conv, r_tbt_last, r_dbd_last)
    print_rigorous_verdict(ra)

    if not args.no_plot:
        plot_results(model, sim, paths_tbt, paths_dbd,
                     conv, r_tbt_last, r_dbd_last, Z_tbt, Z_dbd)
        plot_rigorous_analysis(model, sim, conv, ra)

    if args.excel:
        from excel_export import export_excel
        r_tbt_full = short_rate(paths_tbt, model.r0)
        r_dbd_full = short_rate(paths_dbd, model.r0)
        model_info = {
            "a₁, a₂, a₃": f"{model.a[0]}, {model.a[1]}, {model.a[2]}",
            "σ₁, σ₂, σ₃": f"{model.sigma[0]}, {model.sigma[1]}, {model.sigma[2]}",
            "ρ₁₂, ρ₁₃, ρ₂₃": f"0.50, 0.20, 0.30",
            "r₀ (shift)":  f"{model.r0}",
        }
        sim_info = {
            "N (dates)":       N,
            "P (trajectoires)": P,
            "D (Sobol)":       D,
            "3N (total dims)": 3 * N,
            "MT dims":         max(0, 3*N - D),
            "T_N (maturité)":  f"{dates[-1]:.2f} ans",
            "seed_sobol":      args.seed_sobol,
            "seed_mt":         args.seed_mt,
            "P_print (Excel)": min(args.P_print, P),
        }
        print(f"\nExport Excel ({min(args.P_print, P)} trajectoires affichées)...")
        fname = export_excel(
            Z_tbt      = Z_tbt,
            Z_dbd      = Z_dbd,
            paths_tbt  = paths_tbt,
            paths_dbd  = paths_dbd,
            r_tbt      = r_tbt_full,
            r_dbd      = r_dbd_full,
            conv       = conv,
            dates      = sim.dates,
            D          = D,
            r0         = model.r0,
            mean_anal  = analytical_mean(model, sim.dates),
            var_anal   = analytical_variance(model, sim.dates),
            model_info = model_info,
            sim_info   = sim_info,
            ra         = ra,
            P_print    = args.P_print,
            filename   = args.excel_file,
        )
        print(f"  ✓ Fichier Excel généré : {fname}")


if __name__ == "__main__":
    main()
