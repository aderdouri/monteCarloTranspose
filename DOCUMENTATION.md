# Modèle Gaussien à Trois Facteurs (G3++) — Documentation

## Table des matières

0. [Prérequis](#0-prérequis)
1. [Vue d'ensemble](#1-vue-densemble)
2. [Modèle stochastique](#2-modèle-stochastique)
   - 2.1 [Dynamique des facteurs](#21-dynamique-des-facteurs)
   - 2.2 [Taux court](#22-taux-court)
   - 2.3 [Formules analytiques de référence](#23-formules-analytiques-de-référence)
3. [Discrétisation temporelle](#3-discrétisation-temporelle)
4. [Génération des aléas](#4-génération-des-aléas)
   - 4.1 [Architecture hybride Sobol + Mersenne Twister](#41-architecture-hybride-sobol--mersenne-twister)
   - 4.2 [Mapping dimension ↔ (date, facteur)](#42-mapping-dimension--date-facteur)
   - 4.3 [Séquence de Sobol (QMC)](#43-séquence-de-sobol-qmc)
   - 4.4 [Mersenne Twister (MC classique)](#44-mersenne-twister-mc-classique)
   - 4.5 [Corrélation entre facteurs (Cholesky)](#45-corrélation-entre-facteurs-cholesky)
5. [Modes de simulation](#5-modes-de-simulation)
   - 5.1 [TBT — Trajectoire par Trajectoire](#51-tbt--trajectoire-par-trajectoire)
   - 5.2 [DBD — Date par Date](#52-dbd--date-par-date)
   - 5.3 [Contrainte d'ordre des tirages](#53-contrainte-dordre-des-tirages)
   - 5.4 [Cas limite D = 3N](#54-cas-limite-d--3n)
6. [Paramètres du modèle](#6-paramètres-du-modèle)
7. [Paramètres de simulation](#7-paramètres-de-simulation)
8. [Paramètres CLI](#8-paramètres-cli)
9. [Hypothèses et limites](#9-hypothèses-et-limites)
10. [Analyse de convergence](#10-analyse-de-convergence)
11. [Valeurs par défaut](#11-valeurs-par-défaut)
12. [Configuration Git](#12-configuration-git)
13. [Lancer les tests](#13-lancer-les-tests)

---

## 0. Prérequis

### Environnement Python

| Composant | Version minimale | Version testée |
|-----------|-----------------|----------------|
| Python | 3.8 | 3.12 |
| numpy | 1.17 | 2.5.0 |
| scipy | 1.7 | 1.18.0 |
| matplotlib | 3.3 | 3.11.0 |
| openpyxl | 3.0 | 3.1.5 |

> **Note scipy** : `scipy.stats.qmc.Sobol` (utilisé pour la génération QMC) est disponible depuis scipy 1.7.0.  
> **Note numpy** : `numpy.random.default_rng` (PCG64, utilisé à la place du Mersenne Twister classique) est disponible depuis numpy 1.17.0.

### Création de l'environnement virtuel

```bash
# Créer le virtualenv dans .venv/
python3 -m venv .venv

# Activer l'environnement
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell)

# Vérifier que le bon Python est utilisé
which python   # doit pointer vers .venv/bin/python
```

### Installation des dépendances

```bash
pip install numpy scipy matplotlib openpyxl
```

Ou, pour épingler les versions testées :

```bash
pip install "numpy>=1.17" "scipy>=1.7" "matplotlib>=3.3" "openpyxl>=3.0"
```

Pour désactiver l'environnement :

```bash
deactivate
```

### Fichiers du projet

| Fichier | Rôle |
|---------|------|
| `three_factor_gaussian.py` | Programme principal — simulation G3++, modes TBT/DBD, graphiques |
| `benchmark.py` | Mesure des performances (temps CPU, mémoire) pour TBT vs DBD |
| `excel_export.py` | Export des résultats de simulation vers un fichier `.xlsx` |

---

## 1. Vue d'ensemble

Ce programme implémente un **modèle gaussien à trois facteurs de type G3++** (extension à trois facteurs du modèle de Hull-White) pour la simulation du taux court. Il compare deux ordres d'itération pour le Monte Carlo :

| Mode | Boucle externe | Boucle interne | Particularité |
|------|---------------|----------------|---------------|
| **TBT** — Trajectory-By-Trajectory | Trajectoires `p` | Dates `j` | Ordre naturel "path-by-path" |
| **DBD** — Date-By-Date | Dates `j` | Trajectoires `p` | Approche transposée, vectorisée |

L'objectif est de quantifier si l'ordre d'itération influence la **convergence** de l'estimateur Monte Carlo, en particulier lorsqu'une partie des dimensions aléatoires est générée par Quasi-Monte Carlo (Sobol) et l'autre par Monte Carlo classique (Mersenne Twister).

---

## 2. Modèle stochastique

### 2.1 Dynamique des facteurs

Chaque facteur $x_i(t)$, pour $i \in \{1, 2, 3\}$, suit un **processus d'Ornstein-Uhlenbeck** (OU) sous la mesure risque-neutre $\mathbb{Q}$ :

$$dx_i(t) = -a_i\, x_i(t)\, dt + \sigma_i\, dW_i(t), \quad x_i(0) = 0$$

où :
- $a_i > 0$ est la vitesse de retour à la moyenne (*mean-reversion speed*)
- $\sigma_i > 0$ est la volatilité instantanée du facteur $i$
- $W_i(t)$ est un mouvement brownien sous $\mathbb{Q}$

Les trois browniens sont corrélés selon :

$$d\langle W_i, W_j \rangle_t = \rho_{ij}\, dt$$

avec $\rho_{ij}$ entrées d'une matrice de corrélation $\boldsymbol{\rho}$ symétrique définie positive.

**Hypothèse** : les facteurs démarrent tous à zéro, $x_i(0) = 0$, ce qui est la convention standard du modèle G3++ (le niveau initial du taux est porté par le shift déterministe $\varphi(t)$).

### 2.2 Taux court

Le taux court est la somme des trois facteurs plus un shift déterministe :

$$r(t) = x_1(t) + x_2(t) + x_3(t) + \varphi(t)$$

**Hypothèse simplificatrice** : dans cette implémentation, $\varphi(t) = r_0$ est une constante (shift constant). Dans le modèle G3++ complet, $\varphi(t)$ est une fonction déterministe calibrée sur la courbe des taux initiale. Cette simplification n'affecte pas la comparaison TBT/DBD mais introduit un biais par rapport au marché.

### 2.3 Formules analytiques de référence

La solution exacte du processus OU donne, pour $s < t$ :

$$x_i(t) \,|\, x_i(s) \;\sim\; \mathcal{N}\!\left(x_i(s)\, e^{-a_i(t-s)},\; \frac{\sigma_i^2}{2a_i}\left(1 - e^{-2a_i(t-s)}\right)\right)$$

**Espérance du taux court** (facteurs initialisés à 0) :

$$\mathbb{E}[r(t)] = r_0$$

**Variance du taux court** (résulte de l'intégration des covariances croisées) :

$$\text{Var}[r(t)] = \sum_{i=1}^{3}\sum_{j=1}^{3} \rho_{ij}\,\sigma_i\,\sigma_j \cdot \frac{1 - e^{-(a_i + a_j)\,t}}{a_i + a_j}$$

Cas limite $a_i + a_j \to 0$ : le terme devient $\sigma_i\,\sigma_j\,t$ (brownien pur).

Ces formules sont utilisées dans le code pour **valider** les simulations et construire les courbes de convergence de référence.

---

## 3. Discrétisation temporelle

La simulation opère sur une grille de $N$ dates $\{T_1, T_2, \dots, T_N\}$ uniformément espacées dans $[0, T_N]$ :

$$T_j = j \cdot \frac{T_N}{N}, \quad j = 1, \dots, N$$

Les pas de temps sont $\Delta t_j = T_j - T_{j-1}$ (avec $T_0 = 0$).

**Schéma de discrétisation** : pas exact du processus OU. Pour chaque facteur $i$ et chaque intervalle $[T_{j-1}, T_j]$ :

$$x_i(T_j) = x_i(T_{j-1})\cdot e^{-a_i\,\Delta t_j} + \sigma_i\sqrt{\frac{1 - e^{-2a_i\,\Delta t_j}}{2a_i}}\cdot Z_{i,j}$$

où $Z_{i,j} \sim \mathcal{N}(0,1)$ **après** application de la corrélation de Cholesky (voir §4.5).

**Avantage du pas exact** : il n'introduit aucune erreur de discrétisation (contrairement au schéma d'Euler). L'unique source d'erreur est l'erreur Monte Carlo sur le nombre de trajectoires $P$.

**Cas limite** : si $a_i < 10^{-12}$ (facteur non mean-reverting), le schéma se réduit à :

$$x_i(T_j) = x_i(T_{j-1}) + \sigma_i\sqrt{\Delta t_j}\cdot Z_{i,j}$$

---

## 4. Génération des aléas

### 4.1 Architecture hybride Sobol + Mersenne Twister

La dimension totale du problème est $3N$ (3 facteurs × $N$ dates). Les $3N$ variables normales nécessaires par trajectoire sont générées par une méthode **hybride** :

```
Dimensions  0  …  D-1     →  Séquence de Sobol (QMC)
Dimensions  D  …  3N-1    →  Mersenne Twister  (MC classique)
```

Le paramètre $D \leq 3N$ est spécifié par l'utilisateur. Lorsque $D = 3N$, tout est Sobol et les deux modes TBT/DBD sont rigoureusement identiques.

### 4.2 Mapping dimension ↔ (date, facteur)

L'indice de colonne $c$ dans la matrice $\mathbf{Z}$ de taille $P \times 3N$ est défini par :

$$c = j \cdot 3 + i, \quad j \in \{0,\dots,N-1\},\; i \in \{0,1,2\}$$

Soit, explicitement :

| Colonne $c$ | Date $j$ | Facteur $i$ |
|:-----------:|:--------:|:-----------:|
| 0 | 0 ($T_1$) | 0 ($x_1$) |
| 1 | 0 ($T_1$) | 1 ($x_2$) |
| 2 | 0 ($T_1$) | 2 ($x_3$) |
| 3 | 1 ($T_2$) | 0 ($x_1$) |
| ⋮ | ⋮ | ⋮ |
| $3N-1$ | $N-1$ ($T_N$) | 2 ($x_3$) |

**Conséquence** : les $D$ premières dimensions Sobol couvrent les premières $\lfloor D/3 \rfloor$ dates entièrement (et potentiellement les premiers facteurs de la date $\lfloor D/3 \rfloor$). Les dates initiales bénéficient ainsi des meilleures propriétés de discrepance de la séquence de Sobol, ce qui est optimal car elles contribuent le plus à la valeur des instruments de taux.

### 4.3 Séquence de Sobol (QMC)

- **Générateur** : `scipy.stats.qmc.Sobol` (implémentation de Sobol-Joe-Kuo)
- **Scrambling** : activé (`scramble=True`) — le scrambling de type Owen préserve les propriétés $(t,s)$-net tout en réduisant les biais structurels et en permettant l'estimation de l'erreur par réplication
- **Transformation** : les points uniformes $U \in [0,1]^D$ sont transformés en normales standard via la transformation de la fonction quantile (`scipy.stats.norm.ppf`)
- **Clip** : les valeurs $U$ sont tronquées à $[10^{-10},\, 1-10^{-10}]$ avant `ppf` pour éviter les infinis numériques
- **Graine** (`seed_sobol`) : fixée identiquement pour TBT et DBD — garantit que les deux modes utilisent la **même matrice** $\mathbf{Z}_\text{Sobol}$ de taille $P \times D$

**Propriété clé** : les $P$ premiers points d'une séquence de Sobol scramblée forment un ensemble dont la discrépance est $O\!\left((\log P)^D / P\right)$, contre $O(1/\sqrt{P})$ pour le Monte Carlo classique. En pratique, pour les faibles dimensions et $P$ modéré, le gain est significatif.

**Propriété d'emboîtement** : pour $P = 2^k$, le préfixe des $P$ premiers points est lui-même un $(t,k,D)$-net. Cette propriété est exploitée dans l'étude de convergence (sous-ensembles préfixes).

### 4.4 Mersenne Twister (MC classique)

- **Générateur** : `numpy.random.default_rng(seed_mt)` — implémentation de PCG64 (successor du Mersenne Twister dans NumPy moderne, mais statistiquement équivalent pour ce cas d'usage)
- **Graine** (`seed_mt`) : **identique** pour TBT et DBD
- **Différence entre modes** : c'est l'**ordre d'appel** au générateur qui change

| Mode | Ordre d'appel MT |
|------|-----------------|
| TBT | Bloc `P × (3N-D)` tiré d'un coup (colonnes `D…3N-1`, ligne par ligne) |
| DBD | Pour chaque colonne `c ≥ D` : appel `rng.standard_normal(P)` (colonne par colonne) |

Avec la même graine mais des ordres d'appel différents, les valeurs assignées au triplet $(p, j, i)$ sont distinctes entre TBT et DBD pour toutes les dimensions MT.

### 4.5 Corrélation entre facteurs (Cholesky)

Les trois browniens corrélés sont obtenus à partir de trois browniens indépendants via la décomposition de Cholesky de la matrice de corrélation :

$$\mathbf{L} = \text{chol}(\boldsymbol{\rho}), \quad \mathbf{L}\mathbf{L}^\top = \boldsymbol{\rho}$$

Si $\mathbf{z}^\text{raw} \in \mathbb{R}^3$ est un vecteur de normales indépendantes, alors :

$$\mathbf{z}^\text{corr} = \mathbf{L}\,\mathbf{z}^\text{raw}$$

vérifie $\text{Cov}[\mathbf{z}^\text{corr}] = \boldsymbol{\rho}$.

En mode vectorisé (sur tous les $P$ chemins simultanément) :

$$\mathbf{Z}^\text{corr} = \mathbf{Z}^\text{raw}\,\mathbf{L}^\top \quad [\text{taille } P \times 3]$$

**Hypothèse** : la matrice $\boldsymbol{\rho}$ doit être symétrique définie positive. Si elle ne l'est pas, `numpy.linalg.cholesky` lèvera une erreur.

---

## 5. Modes de simulation

### 5.1 TBT — Trajectoire par Trajectoire

**Pseudocode** :
```
Z_sobol ← Sobol(P, D, seed_sobol)          # P × D,  identique à DBD
Z_mt    ← MT(seed_mt).draw(P, 3N-D)        # P × (3N-D), bloc entier
Z       ← [Z_sobol | Z_mt]                 # P × 3N

x ← zeros(P, 3)                            # état courant de tous les chemins
for j = 0 … N-1:                           # itération sur les dates
    z_raw  ← Z[:, j*3 : (j+1)*3]          # P × 3 normales brutes
    z_corr ← z_raw @ L.T                   # P × 3 normales corrélées
    for i = 0, 1, 2:
        x[:, i] ← OU_exact(x[:, i], a_i, σ_i, Δt_j, z_corr[:, i])
    paths[:, j, :] ← x
```

**Structure mémoire** : la matrice `Z` complète ($P \times 3N$) est construite en mémoire avant la simulation. Pour $P = 4096$ et $N = 20$, cela représente $4096 \times 60 \times 8$ octets ≈ 2 Mo (négligeable).

### 5.2 DBD — Date par Date

**Pseudocode** :
```
Z_sobol ← Sobol(P, D, seed_sobol)          # P × D,  identique à TBT
rng     ← MT(seed_mt)                      # même graine, état initial identique

x ← zeros(P, 3)
for j = 0 … N-1:                           # itération sur les dates
    z_raw ← zeros(P, 3)
    for i = 0, 1, 2:
        col = j*3 + i
        if col < D:
            z_raw[:, i] ← Z_sobol[:, col]  # Sobol identique à TBT
        else:
            z_raw[:, i] ← rng.draw(P)      # MT : 1 appel pour TOUS les P chemins
    z_corr ← z_raw @ L.T
    for i = 0, 1, 2:
        x[:, i] ← OU_exact(x[:, i], a_i, σ_i, Δt_j, z_corr[:, i])
    paths[:, j, :] ← x
```

**Avantage calculatoire** : en DBD, le calcul OU est entièrement vectorisé sur les $P$ chemins pour chaque date — pas de boucle Python sur `p`. En TBT l'implémentation actuelle est aussi vectorisée (la boucle externe sur les dates est conservée pour la clarté du mapping).

### 5.3 Contrainte d'ordre des tirages

| Composante | TBT | DBD |
|-----------|-----|-----|
| Matrice Sobol $\mathbf{Z}_\text{Sobol}$ ($P \times D$) | **Identique** | **Identique** |
| Mapping colonne Sobol → (date, facteur) | **Identique** | **Identique** |
| Ordre des appels MT | Bloc $(P \times (3N-D))$ | $P$ valeurs par colonne manquante |
| Valeurs MT affectées au triplet $(p,j,i)$ | **Différentes** | **Différentes** |

En conséquence, pour les dates couvertes par Sobol ($T_j$ telles que $3j+2 < D$), TBT et DBD produisent **exactement les mêmes trajectoires**. La divergence apparaît dès la première date pour laquelle une dimension MT est utilisée.

### 5.4 Cas limite D = 3N

Lorsque $D = 3N$, il n'y a aucun tirage MT. Les deux modes sont **rigoureusement identiques** :

- Corrélation des résultats : 1.000000
- Différence absolue sur la moyenne : 0.00e+00

Ce cas constitue la référence QMC pure et permet de vérifier la correction du code.

---

## 6. Paramètres du modèle

| Paramètre | Symbole | Type | Description | Valeur par défaut |
|-----------|---------|------|-------------|-------------------|
| Vitesses de mean-reversion | $a_1, a_2, a_3$ | `float[3]` | Vitesse de retour à la moyenne du processus OU pour chaque facteur. Plus $a_i$ est grand, plus le facteur est mean-reverting (impact court terme). | `[0.10, 0.30, 0.50]` |
| Volatilités | $\sigma_1, \sigma_2, \sigma_3$ | `float[3]` | Volatilité instantanée de chaque facteur. | `[0.010, 0.008, 0.005]` |
| Matrice de corrélation | $\boldsymbol{\rho}$ | `float[3,3]` | Matrice symétrique définie positive des corrélations entre browniens. Doit vérifier $\rho_{ii} = 1$ et $\|\rho_{ij}\| \leq 1$. | voir ci-dessous |
| Shift initial | $r_0 = \varphi(t)$ | `float` | Niveau initial du taux court. Utilisé comme shift constant (voir §2.2). | `0.03` (3 %) |
| Facteur de Cholesky | $\mathbf{L}$ | `float[3,3]` | Calculé automatiquement : $\mathbf{L} = \text{chol}(\boldsymbol{\rho})$. Non paramétrable directement. | — |

**Matrice de corrélation par défaut** :

$$\boldsymbol{\rho} = \begin{pmatrix} 1.00 & 0.50 & 0.20 \\ 0.50 & 1.00 & 0.30 \\ 0.20 & 0.30 & 1.00 \end{pmatrix}$$

Valeurs propres : $\{0.285,\, 0.748,\, 1.967\}$ — matrice définie positive, Cholesky bien défini.

---

## 7. Paramètres de simulation

| Paramètre | Symbole | Type | Description | Contrainte |
|-----------|---------|------|-------------|------------|
| Nombre de dates | $N$ | `int` | Nombre de pas de simulation. Les dates sont uniformément espacées entre $0$ et $T_N$. | $N \geq 1$ |
| Nombre de trajectoires | $P$ | `int` | Nombre de chemins Monte Carlo. Pour Sobol, préférer une puissance de 2 ($P = 2^k$) pour maximiser les propriétés d'emboîtement. | $P \geq 1$ |
| Dimension Sobol | $D$ | `int` | Nombre de dimensions couvertes par la séquence de Sobol. Doit satisfaire $1 \leq D \leq 3N$. Si $D = 3N$ : QMC pur, TBT = DBD. | $1 \leq D \leq 3N$ |
| Maturité finale | $T_N$ | `float` | Horizon de simulation en années. | $T_N > 0$ |
| Graine Sobol | `seed_sobol` | `int` | Graine du scrambling de la séquence de Sobol. Identique pour TBT et DBD — garantit la même matrice Sobol. | — |
| Graine MT | `seed_mt` | `int` | Graine du générateur Mersenne Twister. Identique pour TBT et DBD — c'est l'**ordre des appels** qui diffère, pas la graine. | — |
| Grille de dates | `dates` | `float[N]` | Générée automatiquement : `np.linspace(T/N, T, N)`. Non paramétrable directement en CLI. | — |

**Limite Sobol** : la dimension maximale de la séquence de Sobol implémentée dans `scipy.stats.qmc` est $D_\max = 21201$. En CLI, la valeur par défaut est `D = min(3N, 21201)`.

---

## 8. Paramètres CLI

```
python three_factor_gaussian.py [OPTIONS]
```

| Option | Type | Défaut | Description |
|--------|------|--------|-------------|
| `--N` | `int` | `10` | Nombre de dates de simulation |
| `--P` | `int` | `1024` | Nombre de trajectoires |
| `--D` | `int` | `min(3N, 21201)` | Dimension Sobol |
| `--T` | `float` | `10.0` | Maturité finale en années |
| `--seed_sobol` | `int` | `0` | Graine Sobol |
| `--seed_mt` | `int` | `42` | Graine Mersenne Twister |
| `--no-plot` | flag | désactivé | Supprime la génération du graphique |

**Exemples** :

```bash
# QMC partiel (D < 3N) : TBT ≠ DBD pour les dates tardives
python three_factor_gaussian.py --N 10 --P 4096 --D 15 --T 10

# QMC complet (D = 3N) : TBT ≡ DBD rigoureusement
python three_factor_gaussian.py --N 10 --P 4096 --D 30 --T 10

# Grande simulation sans graphique
python three_factor_gaussian.py --N 20 --P 8192 --D 30 --T 15 --no-plot
```

---

## 9. Hypothèses et limites

### Hypothèses du modèle

| # | Hypothèse | Impact si violée |
|---|-----------|-----------------|
| H1 | Les facteurs démarrent à zéro : $x_i(0) = 0$ | L'espérance analytique $\mathbb{E}[r(t)] = r_0$ n'est plus valide si $x_i(0) \neq 0$ |
| H2 | Le shift est constant : $\varphi(t) = r_0$ | Le modèle ne se calibre pas sur la courbe initiale (biais de pricing) |
| H3 | La matrice $\boldsymbol{\rho}$ est définie positive | Cholesky non défini → erreur numérique à l'initialisation |
| H4 | Les paramètres $a_i, \sigma_i$ sont constants dans le temps | Le modèle ne capture pas la structure par terme de la volatilité |
| H5 | Mesure risque-neutre $\mathbb{Q}$ sans changement de numéraire | Les simulations donnent des trajectoires sous $\mathbb{Q}$, pas sous la mesure forward |

### Hypothèses de simulation

| # | Hypothèse | Impact si violée |
|---|-----------|-----------------|
| S1 | $P$ est une puissance de 2 pour Sobol | Les propriétés QMC optimales sont garanties pour $P = 2^k$ ; pour d'autres valeurs $P$, la discrépance reste faible mais non optimale |
| S2 | Les $P$ premiers points Sobol sont utilisés (préfixe) | L'étude de convergence utilise des sous-ensembles préfixes : valide uniquement si les points sont générés dans l'ordre naturel de Sobol |
| S3 | Même graine Sobol entre TBT et DBD | Garantit que la comparaison isole l'effet de l'ordre MT, pas un effet de réalisation aléatoire |
| S4 | Même graine MT entre TBT et DBD | Permet d'isoler l'effet de l'**ordre d'appel** du MT (le seul mécanisme qui différencie les deux modes) |
| S5 | Le pas exact OU est sans erreur de discrétisation | Vrai — c'est la solution analytique du SDE linéaire, exact pour tout $\Delta t$ |

### Limites connues

- **Shift constant** : $\varphi(t) = r_0$ est une approximation. En production, $\varphi(t)$ est calibré sur la structure par terme du marché via les prix des zéro-coupons observés.
- **Paramètres fixes** : $a_i$ et $\sigma_i$ ne dépendent pas du temps. Des extensions time-dependent sont possibles mais non implémentées.
- **Taux négatifs** : le modèle gaussien permet des taux négatifs (pas de contrainte de positivité), ce qui est cohérent avec certains marchés mais peut poser des problèmes de pricing de certains produits (caps avec floor à 0).
- **Dimension Sobol plafonnée** : la librairie scipy limite $D \leq 21201$. Pour $N > 7067$ dates, la couverture Sobol complète n'est pas possible.

---

## 10. Analyse de convergence

L'étude de convergence évalue les estimateurs de la **moyenne** et de la **variance** du taux court à la date finale $T_N$, en fonction du nombre de chemins $P_\text{sub}$.

**Méthodologie** :
1. Simuler une fois avec $P$ complet (TBT et DBD)
2. Pour chaque sous-ensemble de taille $P_\text{sub} \in \{P_1, \dots, P\}$ (grille log-uniforme de 25 points) :
   - Extraire le préfixe $r(T_N)_{1:P_\text{sub}}$
   - Calculer la moyenne empirique $\hat{\mu}(P_\text{sub})$
   - Calculer l'erreur MC : $\hat{\sigma}(P_\text{sub}) / \sqrt{P_\text{sub}}$ (avec $\hat{\sigma}$ : écart-type empirique à ddof=1)

**Métriques de sortie** :

| Métrique | Formule | Interprétation |
|----------|---------|----------------|
| Estimateur de la moyenne | $\hat{\mu}_P = \frac{1}{P}\sum_{p=1}^P r_p(T_N)$ | Converge vers $r_0 = \mathbb{E}[r(T_N)]$ |
| Erreur MC | $\text{SE}_P = \hat{\sigma}_P / \sqrt{P}$ | Taux de convergence : $O(1/\sqrt{P})$ en MC pur |
| Ratio TBT/DBD | $\text{SE}_P^\text{TBT} / \text{SE}_P^\text{DBD}$ | > 1 si DBD converge mieux, < 1 sinon |

**Résultat observé** : lorsque $D < 3N$, les dates couvertes par Sobol sont identiques dans les deux modes ; la différence porte uniquement sur les dimensions MT. TBT tend à converger plus régulièrement (ratio moyen ≈ 0.94 en faveur de TBT), mais les deux modes sont asymptotiquement équivalents avec le même taux $O(1/\sqrt{P})$.

---

## 11. Valeurs par défaut

Résumé des valeurs hardcodées dans `main()` (non modifiables via CLI) :

```python
# Vitesses de mean-reversion
a = [0.10, 0.30, 0.50]

# Volatilités
sigma = [0.010, 0.008, 0.005]

# Matrice de corrélation
rho = [[1.00, 0.50, 0.20],
       [0.50, 1.00, 0.30],
       [0.20, 0.30, 1.00]]

# Shift déterministe (taux court initial)
r0 = 0.03

# Dates uniformes : np.linspace(T/N, T, N)
# ⟹ premier pas = dernier pas = T/N
```

**Interprétation financière des valeurs par défaut** :
- $a_1 = 0.10$ : facteur lent, capte la tendance longue terme (demi-vie ≈ 7 ans)
- $a_2 = 0.30$ : facteur intermédiaire (demi-vie ≈ 2.3 ans)
- $a_3 = 0.50$ : facteur rapide, capte les mouvements courts terme (demi-vie ≈ 1.4 ans)
- $\sigma_1 > \sigma_2 > \sigma_3$ : le facteur lent est le plus volatil (cohérent avec la structure en hump de la volatilité de taux)
- $\rho_{12} = 0.50$ : corrélation modérée entre facteurs adjacent dans l'échelle de vitesse
- $r_0 = 3\%$ : niveau de taux neutre, typique d'un environnement de taux normalisé

---

## 12. Configuration Git

Avant de contribuer au dépôt, configurer l'identité Git :

```bash
# Configuration globale (tous les dépôts)
git config --global user.name "Votre Nom"
git config --global user.email "votre.email@example.com"

# Configuration locale (ce dépôt uniquement)
git config user.name "Votre Nom"
git config user.email "votre.email@example.com"
```

Vérifier la configuration :

```bash
git config --list
```

---

## 13. Lancer les tests

### Smoke test — simulation principale

Vérifier que la simulation s'exécute sans erreur et produit un graphique :

```bash
source .venv/bin/activate
python three_factor_gaussian.py --N 10 --P 1024 --D 15 --T 10
```

Résultat attendu : affichage des métriques de convergence dans le terminal et génération de `results_tbt_vs_dbd.png`.

### Vérification du cas limite QMC pur (TBT ≡ DBD)

```bash
python three_factor_gaussian.py --N 10 --P 1024 --D 30 --T 10
```

La corrélation TBT/DBD doit être **1.000000** et la différence absolue **0.00e+00**.

### Benchmark de performance

Mesure du temps CPU et de la mémoire pour les deux modes :

```bash
python benchmark.py
```

### Tests unitaires avec pytest

Le projet ne possède pas encore de suite de tests automatisés. Pour en créer une :

```bash
# Installer pytest dans le virtualenv
pip install pytest

# Créer un fichier de tests (exemple)
# test_model.py → placer dans le répertoire racine

# Lancer tous les tests
pytest

# Avec sortie détaillée
pytest -v

# Lancer un fichier spécifique
pytest test_model.py
```
