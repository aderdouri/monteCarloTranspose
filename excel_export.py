"""
Export Excel des matrices de simulation TBT vs DBD.

Structure des onglets
---------------------
  0  Légende          — guide de lecture, code couleur, paramètres de run
  1  Z_Comparaison    — TBT | DBD | DIFF côte à côte (vue synoptique)
  2  Z_TBT            — matrice complète P×3N (Sobol + MT) mode TBT
  3  Z_DBD            — matrice complète P×3N (Sobol + MT) mode DBD
  4  Z_Diff           — Z_TBT − Z_DBD  (0 sur la partie Sobol, ≠ 0 sur MT)
  5  Taux_TBT         — taux court r(t) trajectoire par trajectoire
  6  Taux_DBD         — taux court r(t) date par date
  7  Facteurs_TBT     — facteurs x1,x2,x3 (mode TBT)
  8  Facteurs_DBD     — facteurs x1,x2,x3 (mode DBD)
  9  Stats_Date       — moyenne / écart-type par date (TBT, DBD, Analytique)
  10 Convergence      — erreur MC en fonction de P
"""

from __future__ import annotations

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import (
    PatternFill, Font, Alignment, Border, Side, numbers
)
from openpyxl.formatting.rule import ColorScaleRule, CellIsRule, FormulaRule
from openpyxl.utils import get_column_letter

# =============================================================================
# Palette de couleurs
# =============================================================================

# En-têtes principaux
C_SOBOL_HDR  = "2E75B6"   # bleu  — colonnes Sobol
C_MT_HDR     = "ED7D31"   # orange — colonnes MT
C_SECTION    = "404040"   # gris foncé — titres de section
C_ANAL       = "70AD47"   # vert  — valeurs analytiques

# Données
C_ROW_A      = "FFFFFF"   # blanc
C_ROW_B      = "F2F2F2"   # gris très clair (lignes paires)
C_DIFF_ZERO  = "E2EFDA"   # vert pâle — diff = 0 (partie Sobol)
C_DIFF_NZ    = "FCE4D6"   # orange pâle — diff ≠ 0 (partie MT)

# Résumés
C_MEAN_ROW   = "BDD7EE"   # bleu clair — ligne moyenne MC
C_STD_ROW    = "DDEEFF"   # bleu encore plus clair — ligne écart-type MC
C_ANAL_ROW   = "E2EFDA"   # vert pâle — ligne analytique

WHITE_FONT   = Font(color="FFFFFF", bold=True, size=9)
BOLD         = Font(bold=True)
HEADER_FONT  = Font(bold=True, size=9)
DATA_FONT    = Font(size=9)
TITLE_FONT   = Font(bold=True, size=11)

NUM_FMT_4    = "0.0000"
NUM_FMT_6    = "0.000000"
NUM_FMT_SCI  = "0.00E+00"

THIN = Side(style="thin", color="AAAAAA")
BORDER_THIN = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
BORDER_SECTION = Border(bottom=Side(style="medium", color="404040"))

CENTER = Alignment(horizontal="center", vertical="center", wrap_text=False)
RIGHT  = Alignment(horizontal="right",  vertical="center")
LEFT   = Alignment(horizontal="left",   vertical="center")


# =============================================================================
# Utilitaires
# =============================================================================

def _fill(hex_color: str) -> PatternFill:
    return PatternFill(fill_type="solid", fgColor=hex_color)


def _set_col_width(ws, col: int, width: float) -> None:
    ws.column_dimensions[get_column_letter(col)].width = width


def _write_header_cell(ws, row: int, col: int, value,
                       bg: str, font: Font = None,
                       num_fmt: str = None) -> None:
    cell = ws.cell(row=row, column=col, value=value)
    cell.fill      = _fill(bg)
    cell.font      = font or WHITE_FONT
    cell.alignment = CENTER
    cell.border    = BORDER_THIN
    if num_fmt:
        cell.number_format = num_fmt


def _write_data_cell(ws, row: int, col: int, value,
                     even_row: bool = False,
                     num_fmt: str = NUM_FMT_4,
                     bg: str = None) -> None:
    cell = ws.cell(row=row, column=col, value=value)
    cell.font      = DATA_FONT
    cell.alignment = RIGHT
    cell.border    = BORDER_THIN
    if bg:
        cell.fill = _fill(bg)
    elif even_row:
        cell.fill = _fill(C_ROW_B)
    if num_fmt:
        cell.number_format = num_fmt


def _freeze(ws, row: int, col: int) -> None:
    ws.freeze_panes = ws.cell(row=row, column=col)


def _col_label(j: int, i: int, dates: np.ndarray) -> str:
    """Ex: 'T=2.00 / x2'"""
    return f"T={dates[j]:.2f}/x{i+1}"


def _block_header(ws, start_row: int, start_col: int, end_col: int,
                  label: str, bg: str) -> None:
    """Cellule fusionnée pour titre de bloc."""
    ws.merge_cells(
        start_row=start_row, start_column=start_col,
        end_row=start_row,   end_column=end_col
    )
    cell = ws.cell(row=start_row, column=start_col, value=label)
    cell.fill      = _fill(bg)
    cell.font      = Font(bold=True, size=10, color="FFFFFF")
    cell.alignment = CENTER
    cell.border    = BORDER_THIN


# =============================================================================
# Onglet 0 — Légende
# =============================================================================

def _sheet_legende(wb: Workbook, model_info: dict, sim_info: dict) -> None:
    ws = wb.create_sheet("Légende")
    ws.sheet_view.showGridLines = False

    def title(row, txt):
        c = ws.cell(row=row, column=2, value=txt)
        c.font = Font(bold=True, size=13, color="2E75B6")
        c.alignment = LEFT
        ws.row_dimensions[row].height = 20

    def sub(row, txt, color="404040"):
        c = ws.cell(row=row, column=2, value=txt)
        c.font = Font(bold=True, size=10, color=color)
        c.alignment = LEFT

    def kv(row, key, val):
        k = ws.cell(row=row, column=2, value=key)
        k.font = Font(bold=True, size=9)
        k.alignment = LEFT
        v = ws.cell(row=row, column=3, value=val)
        v.font = Font(size=9)
        v.alignment = LEFT

    def legend_row(row, bg, label, desc):
        ws.cell(row=row, column=2).fill      = _fill(bg)
        ws.cell(row=row, column=2).border    = BORDER_THIN
        ws.cell(row=row, column=3, value=label).font  = Font(bold=True, size=9)
        ws.cell(row=row, column=3).alignment = LEFT
        ws.cell(row=row, column=4, value=desc).font   = Font(size=9)
        ws.cell(row=row, column=4).alignment = LEFT
        ws.row_dimensions[row].height = 15

    r = 2
    title(r, "Modèle Gaussien 3 Facteurs (G3++) — Comparaison TBT vs DBD"); r += 2

    sub(r, "PARAMÈTRES DU MODÈLE"); r += 1
    for k, v in model_info.items():
        kv(r, k, v); r += 1
    r += 1

    sub(r, "PARAMÈTRES DE SIMULATION"); r += 1
    for k, v in sim_info.items():
        kv(r, k, v); r += 1
    r += 1

    sub(r, "STRUCTURE DES ONGLETS"); r += 1
    sheets = [
        ("Légende",         "Ce guide"),
        ("Z_Comparaison",   "Vue synoptique TBT | DBD | DIFF côte à côte (P_print lignes)"),
        ("Z_TBT",           "Matrice complète Z de taille P×3N — mode Trajectoire-par-Trajectoire"),
        ("Z_DBD",           "Matrice complète Z de taille P×3N — mode Date-par-Date"),
        ("Z_Diff",          "Z_TBT − Z_DBD : 0 sur colonnes Sobol (identiques), ≠0 sur colonnes MT"),
        ("Taux_TBT",        "Taux court r(t) = x1+x2+x3+r0 pour chaque trajectoire (TBT)"),
        ("Taux_DBD",        "Taux court r(t) = x1+x2+x3+r0 pour chaque trajectoire (DBD)"),
        ("Facteurs_TBT",    "Valeurs des facteurs x1,x2,x3 par date et trajectoire (TBT)"),
        ("Facteurs_DBD",    "Valeurs des facteurs x1,x2,x3 par date et trajectoire (DBD)"),
        ("Stats_Date",          "Moyenne, écart-type MC et analytique par date — TBT vs DBD"),
        ("Convergence",         "Erreur MC de la moyenne à T_N en fonction de P"),
        ("Analyse_Rigoureuse",  "4 tests statistiques : pente log-log, MSE, KS, bootstrap IC 95%"),
    ]
    for name, desc in sheets:
        kv(r, name, desc); r += 1
    r += 1

    sub(r, "CODE COULEUR"); r += 1
    legend_row(r, C_SOBOL_HDR, "Bleu",        "Colonnes couvertes par la séquence de Sobol (dims 0…D-1)"); r += 1
    legend_row(r, C_MT_HDR,    "Orange",      "Colonnes couvertes par le Mersenne Twister (dims D…3N-1)"); r += 1
    legend_row(r, C_DIFF_ZERO, "Vert pâle",  "Différence = 0 : les deux modes sont identiques (Sobol)"); r += 1
    legend_row(r, C_DIFF_NZ,   "Orange pâle","Différence ≠ 0 : les deux modes diffèrent (MT)"); r += 1
    legend_row(r, C_MEAN_ROW,  "Bleu clair", "Ligne résumé : moyenne empirique MC"); r += 1
    legend_row(r, C_ANAL_ROW,  "Vert pâle",  "Ligne résumé : valeur analytique (référence)"); r += 1
    r += 1

    sub(r, "INTERPRÉTATION CLÉ"); r += 1
    notes = [
        "• Les colonnes Sobol sont IDENTIQUES dans Z_TBT et Z_DBD (même graine, même ordre).",
        "• Les colonnes MT diffèrent car l'ordre d'appel au générateur change entre les deux modes.",
        "• Dans Z_Diff : une colonne entière à 0 signifie que cette (date, facteur) est couverte par Sobol.",
        "• Les trajectoires TBT et DBD sont identiques pour les dates dont toutes les 3 colonnes sont Sobol.",
        f"• Frontière Sobol/MT : dimension {sim_info.get('D', '?')} → "
        f"dates 0 à {int(sim_info.get('D', 0))//3 - 1} entièrement Sobol.",
    ]
    for note in notes:
        c = ws.cell(row=r, column=2, value=note)
        c.font = Font(size=9, italic=True)
        c.alignment = LEFT
        ws.row_dimensions[r].height = 14
        r += 1

    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 28
    ws.column_dimensions["D"].width = 75
    ws.row_dimensions[2].height = 22


# =============================================================================
# Construction de l'en-tête à 3 lignes pour les matrices Z
# =============================================================================

def _write_z_headers(ws, start_row: int, start_col: int,
                     N: int, D: int, dates: np.ndarray,
                     path_col: bool = True) -> int:
    """
    Écrit 3 lignes d'en-tête :
      ligne +0 : col 3N   (index absolu)
      ligne +1 : T=x.xx   (date)
      ligne +2 : x1/x2/x3 (facteur)

    Retourne la première ligne de données.
    """
    factor_names = ["x₁", "x₂", "x₃"]
    # ligne d'index
    if path_col:
        _write_header_cell(ws, start_row,   start_col, "Chemin", C_SECTION)
        _write_header_cell(ws, start_row+1, start_col, "",       C_SECTION)
        _write_header_cell(ws, start_row+2, start_col, "",       C_SECTION)

    for j in range(N):
        for i in range(3):
            col = j * 3 + i
            ecol = start_col + (1 if path_col else 0) + col
            bg = C_SOBOL_HDR if col < D else C_MT_HDR
            # ligne 1 : index absolu
            _write_header_cell(ws, start_row,   ecol, col,               bg)
            # ligne 2 : date
            _write_header_cell(ws, start_row+1, ecol, f"T={dates[j]:.2f}", bg)
            # ligne 3 : facteur
            _write_header_cell(ws, start_row+2, ecol, factor_names[i],   bg)

    return start_row + 3


# =============================================================================
# Écriture d'un bloc Z (P_print × 3N) + ligne Moyenne + Écart-type
# =============================================================================

def _write_z_block(ws, data_row: int, start_col: int,
                   Z: np.ndarray, P_print: int, N: int, D: int,
                   path_col: bool = True, path_offset: int = 0,
                   diff_mode: bool = False) -> int:
    total_dim = 3 * N

    for p in range(P_print):
        row = data_row + p
        even = (p % 2 == 0)
        if path_col:
            c = ws.cell(row=row, column=start_col, value=p + path_offset + 1)
            c.font = Font(bold=True, size=9)
            c.fill = _fill(C_ROW_B if even else C_ROW_A)
            c.alignment = CENTER
            c.border = BORDER_THIN

        for col in range(total_dim):
            ecol = start_col + (1 if path_col else 0) + col
            val  = float(Z[p, col])

            if diff_mode:
                bg = C_DIFF_ZERO if abs(val) < 1e-12 else C_DIFF_NZ
            else:
                bg = C_ROW_B if even else C_ROW_A

            _write_data_cell(ws, row, ecol, val,
                             even_row=False, num_fmt=NUM_FMT_4, bg=bg)

    # Lignes résumé
    sum_row   = data_row + P_print
    std_row   = sum_row + 1
    label_col = start_col
    data_start = start_col + (1 if path_col else 0)

    for lbl, row, bg in [("Moyenne", sum_row, C_MEAN_ROW),
                          ("Écart-type", std_row, C_STD_ROW)]:
        if path_col:
            c = ws.cell(row=row, column=label_col, value=lbl)
            c.fill = _fill(bg); c.font = BOLD; c.alignment = CENTER
            c.border = BORDER_THIN

        for col in range(total_dim):
            ecol = data_start + col
            val = float(Z[:P_print, col].mean() if lbl == "Moyenne"
                        else Z[:P_print, col].std(ddof=1))
            _write_data_cell(ws, row, ecol, val, bg=bg, num_fmt=NUM_FMT_4)

    return std_row + 1


# =============================================================================
# Onglet Z_Comparaison — vue synoptique
# =============================================================================

def _sheet_z_comparaison(wb: Workbook, Z_tbt: np.ndarray, Z_dbd: np.ndarray,
                          N: int, D: int, dates: np.ndarray, P_print: int) -> None:
    ws = wb.create_sheet("Z_Comparaison")
    ws.sheet_view.showGridLines = False
    total_dim = 3 * N

    # Titres des 3 blocs
    gap = 2   # colonnes de séparation entre blocs
    # col 1 = chemin, cols 2..3N+1 = Z_TBT
    # gap
    # col 3N+3 = chemin, cols 3N+4..6N+3 = Z_DBD
    # gap
    # col 6N+6 = chemin, cols 6N+7..9N+6 = DIFF

    b1_start = 1
    b2_start = b1_start + 1 + total_dim + gap
    b3_start = b2_start + 1 + total_dim + gap

    b1_end = b1_start + total_dim      # inclus chemin
    b2_end = b2_start + total_dim
    b3_end = b3_start + total_dim

    _block_header(ws, 1, b1_start, b1_end, "Z  —  TBT (Trajectoire par Trajectoire)", C_SOBOL_HDR)
    _block_header(ws, 1, b2_start, b2_end, "Z  —  DBD (Date par Date)", C_MT_HDR)
    _block_header(ws, 1, b3_start, b3_end, "Z_DIFF  =  Z_TBT − Z_DBD", C_SECTION)

    for b_start, Z, diff in [(b1_start, Z_tbt, False),
                              (b2_start, Z_dbd, False),
                              (b3_start, Z_tbt - Z_dbd, True)]:
        _write_z_headers(ws, 2, b_start, N, D, dates, path_col=True)
        _write_z_block(ws, 5, b_start, Z, P_print, N, D,
                       path_col=True, diff_mode=diff)

    _freeze(ws, 5, 2)
    # Largeurs
    ws.column_dimensions["A"].width = 4
    for col in range(1, b3_end + 5):
        ltr = get_column_letter(col)
        ws.column_dimensions[ltr].width = 9


# =============================================================================
# Onglet Z_TBT / Z_DBD (matrice complète)
# =============================================================================

def _sheet_z_full(wb: Workbook, Z: np.ndarray, name: str,
                  N: int, D: int, dates: np.ndarray, P_print: int,
                  diff_mode: bool = False) -> None:
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False

    _write_z_headers(ws, 1, 1, N, D, dates, path_col=True)
    _write_z_block(ws, 4, 1, Z, P_print, N, D,
                   path_col=True, diff_mode=diff_mode)

    _freeze(ws, 4, 2)
    ws.column_dimensions[get_column_letter(1)].width = 9
    for col in range(2, 3*N + 3):
        ws.column_dimensions[get_column_letter(col)].width = 9


# =============================================================================
# Onglet Taux_TBT / Taux_DBD
# =============================================================================

def _sheet_taux(wb: Workbook, r_paths: np.ndarray, name: str,
                dates: np.ndarray, P_print: int,
                mean_anal: np.ndarray, std_anal: np.ndarray) -> None:
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    N = len(dates)

    # En-tête
    _write_header_cell(ws, 1, 1, "Chemin \\ Date", C_SECTION)
    for j, t in enumerate(dates):
        _write_header_cell(ws, 1, j + 2, f"T={t:.2f}", C_SOBOL_HDR)

    # Données
    for p in range(P_print):
        row  = p + 2
        even = (p % 2 == 0)
        c = ws.cell(row=row, column=1, value=p + 1)
        c.font = BOLD; c.alignment = CENTER; c.border = BORDER_THIN
        c.fill = _fill(C_ROW_B if even else C_ROW_A)
        for j in range(N):
            _write_data_cell(ws, row, j + 2, float(r_paths[p, j]),
                             even_row=even, num_fmt=NUM_FMT_6)

    # Résumés
    last = P_print + 2
    summaries = [
        ("Moy MC",    C_MEAN_ROW, lambda j: float(r_paths[:P_print, j].mean())),
        ("Std MC",    C_STD_ROW,  lambda j: float(r_paths[:P_print, j].std(ddof=1))),
        ("Moy Anal",  C_ANAL_ROW, lambda j: float(mean_anal[j])),
        ("Std Anal",  C_ANAL_ROW, lambda j: float(std_anal[j])),
    ]
    for offset, (lbl, bg, fn) in enumerate(summaries):
        row = last + offset
        c = ws.cell(row=row, column=1, value=lbl)
        c.fill = _fill(bg); c.font = BOLD; c.alignment = CENTER; c.border = BORDER_THIN
        for j in range(N):
            _write_data_cell(ws, row, j + 2, fn(j), bg=bg, num_fmt=NUM_FMT_6)

    _freeze(ws, 2, 2)
    ws.column_dimensions[get_column_letter(1)].width = 11
    for col in range(2, N + 3):
        ws.column_dimensions[get_column_letter(col)].width = 10


# =============================================================================
# Onglet Facteurs_TBT / Facteurs_DBD
# =============================================================================

def _sheet_facteurs(wb: Workbook, paths: np.ndarray, name: str,
                    dates: np.ndarray, P_print: int) -> None:
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    N = len(dates)
    factor_colors = [C_SOBOL_HDR, "ED7D31", "70AD47"]

    # En-têtes : 3 lignes
    _write_header_cell(ws, 1, 1, "Chemin", C_SECTION)
    _write_header_cell(ws, 2, 1, "",       C_SECTION)
    _write_header_cell(ws, 3, 1, "Facteur", C_SECTION)

    for j, t in enumerate(dates):
        for i in range(3):
            col = j * 3 + i + 2
            bg = factor_colors[i]
            _write_header_cell(ws, 1, col, f"T={t:.2f}", bg)
            _write_header_cell(ws, 2, col, f"Δt={t/max(dates):.2f}", bg,
                               font=Font(size=8, color="FFFFFF"))
            _write_header_cell(ws, 3, col, f"x{i+1}", bg)

    for p in range(P_print):
        row  = p + 4
        even = (p % 2 == 0)
        c = ws.cell(row=row, column=1, value=p + 1)
        c.font = BOLD; c.alignment = CENTER; c.border = BORDER_THIN
        c.fill = _fill(C_ROW_B if even else C_ROW_A)
        for j in range(N):
            for i in range(3):
                col = j * 3 + i + 2
                _write_data_cell(ws, row, col, float(paths[p, j, i]),
                                 even_row=even, num_fmt=NUM_FMT_6)

    _freeze(ws, 4, 2)
    ws.column_dimensions[get_column_letter(1)].width = 9
    for col in range(2, 3*N + 3):
        ws.column_dimensions[get_column_letter(col)].width = 9


# =============================================================================
# Onglet Stats_Date
# =============================================================================

def _sheet_stats(wb: Workbook, r_tbt: np.ndarray, r_dbd: np.ndarray,
                 dates: np.ndarray,
                 mean_anal: np.ndarray, var_anal: np.ndarray) -> None:
    ws = wb.create_sheet("Stats_Date")
    ws.sheet_view.showGridLines = False
    std_anal = np.sqrt(var_anal)

    headers = [
        ("Date (ans)",    C_SECTION),
        ("Moy TBT",       C_SOBOL_HDR),
        ("Moy DBD",       C_MT_HDR),
        ("Moy Analytique", C_ANAL),
        ("Δ Moy TBT-DBD", C_SECTION),
        ("Std TBT",       C_SOBOL_HDR),
        ("Std DBD",       C_MT_HDR),
        ("Std Analytique", C_ANAL),
        ("Δ Std TBT-DBD", C_SECTION),
        ("Var TBT",       C_SOBOL_HDR),
        ("Var DBD",       C_MT_HDR),
        ("Var Analytique", C_ANAL),
    ]
    for col, (lbl, bg) in enumerate(headers, 1):
        _write_header_cell(ws, 1, col, lbl, bg)

    for j, t in enumerate(dates):
        row = j + 2
        even = (j % 2 == 0)
        vals = [
            t,
            float(r_tbt[:, j].mean()),
            float(r_dbd[:, j].mean()),
            float(mean_anal[j]),
            float(r_tbt[:, j].mean() - r_dbd[:, j].mean()),
            float(r_tbt[:, j].std(ddof=1)),
            float(r_dbd[:, j].std(ddof=1)),
            float(std_anal[j]),
            float(r_tbt[:, j].std(ddof=1) - r_dbd[:, j].std(ddof=1)),
            float(r_tbt[:, j].var(ddof=1)),
            float(r_dbd[:, j].var(ddof=1)),
            float(var_anal[j]),
        ]
        for col, v in enumerate(vals, 1):
            fmt = NUM_FMT_4 if col == 1 else NUM_FMT_6
            _write_data_cell(ws, row, col, v, even_row=even, num_fmt=fmt)

    _freeze(ws, 2, 2)
    for col in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(col)].width = 16


# =============================================================================
# Onglet Convergence
# =============================================================================

def _sheet_convergence(wb: Workbook, conv: dict,
                        true_mean: float, true_var: float) -> None:
    ws = wb.create_sheet("Convergence")
    ws.sheet_view.showGridLines = False

    headers = [
        ("P",              C_SECTION),
        ("Moy TBT",        C_SOBOL_HDR),
        ("Err MC TBT",     C_SOBOL_HDR),
        ("Var TBT",        C_SOBOL_HDR),
        ("Moy DBD",        C_MT_HDR),
        ("Err MC DBD",     C_MT_HDR),
        ("Var DBD",        C_MT_HDR),
        ("Ratio Err TBT/DBD", C_SECTION),
        ("Vraie Moyenne",  C_ANAL),
        ("Vraie Variance", C_ANAL),
    ]
    for col, (lbl, bg) in enumerate(headers, 1):
        _write_header_cell(ws, 1, col, lbl, bg)

    n = len(conv["TBT"]["P"])
    for k in range(n):
        row  = k + 2
        even = (k % 2 == 0)
        se_t = conv["TBT"]["se"][k]
        se_d = conv["DBD"]["se"][k]
        ratio = se_t / se_d if abs(se_d) > 1e-15 else 1.0
        vals = [
            int(conv["TBT"]["P"][k]),
            conv["TBT"]["mean"][k],
            se_t,
            conv["TBT"]["var"][k],
            conv["DBD"]["mean"][k],
            se_d,
            conv["DBD"]["var"][k],
            ratio,
            true_mean,
            true_var,
        ]
        fmts = ["0", NUM_FMT_6, NUM_FMT_SCI, NUM_FMT_6,
                NUM_FMT_6, NUM_FMT_SCI, NUM_FMT_6,
                "0.000", NUM_FMT_6, NUM_FMT_6]

        for col, (v, fmt) in enumerate(zip(vals, fmts), 1):
            # colorer le ratio : vert si TBT mieux (< 1), orange si DBD mieux (> 1)
            if col == 8:
                bg = C_DIFF_ZERO if ratio < 1.0 else C_DIFF_NZ
                _write_data_cell(ws, row, col, v, bg=bg, num_fmt=fmt)
            else:
                _write_data_cell(ws, row, col, v, even_row=even, num_fmt=fmt)

    _freeze(ws, 2, 2)
    for col in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(col)].width = 16


# =============================================================================
# Onglet Analyse_Rigoureuse
# =============================================================================

def _sheet_analyse_rigoureuse(wb: Workbook, conv: dict, ra: dict,
                               true_mean: float, true_var: float) -> None:
    ws = wb.create_sheet("Analyse_Rigoureuse")
    ws.sheet_view.showGridLines = False

    # ── Titre ─────────────────────────────────────────────────────────────────
    ws.merge_cells("A1:L1")
    c = ws["A1"]
    c.value     = "Analyse Rigoureuse — Comparaison Statistique TBT vs DBD (4 tests)"
    c.fill      = _fill(C_SOBOL_HDR)
    c.font      = Font(bold=True, size=12, color="FFFFFF")
    c.alignment = CENTER
    ws.row_dimensions[1].height = 22

    row = 3

    # ── Section B : Table log-log ─────────────────────────────────────────────
    sec_b_hdrs = ["P", "SE_TBT", "SE_DBD",
                  "Fit_TBT (P^-α)", "Fit_DBD (P^-α)", "1/√P ref"]
    sec_b_bgs  = [C_SECTION, C_SOBOL_HDR, C_MT_HDR,
                  C_SOBOL_HDR, C_MT_HDR, C_SECTION]

    # titre de section
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(sec_b_hdrs))
    tc = ws.cell(row=row, column=1, value="Test 1 — Pente log-log  SE(P) ∝ P^(-α)")
    tc.fill = _fill(C_SECTION); tc.font = Font(bold=True, size=10, color="FFFFFF")
    tc.alignment = CENTER
    row += 1

    for col, (h, bg) in enumerate(zip(sec_b_hdrs, sec_b_bgs), 1):
        _write_header_cell(ws, row, col, h, bg)
    row += 1

    P_arr  = np.array(conv["TBT"]["P"], dtype=float)
    se_tbt = np.array(conv["TBT"]["se"], dtype=float)
    se_dbd = np.array(conv["DBD"]["se"], dtype=float)
    alpha_t = ra["alpha"].get("TBT", np.nan)
    alpha_d = ra["alpha"].get("DBD", np.nan)

    for k, P_sub in enumerate(P_arr):
        even = k % 2 == 0
        fit_t = se_tbt[0] * (P_arr[0] / P_sub) ** alpha_t if not np.isnan(alpha_t) else None
        fit_d = se_dbd[0] * (P_arr[0] / P_sub) ** alpha_d if not np.isnan(alpha_d) else None
        ref   = se_tbt[0] * np.sqrt(P_arr[0] / P_sub)
        for col, v in enumerate([int(P_sub), se_tbt[k], se_dbd[k], fit_t, fit_d, ref], 1):
            fmt = "0" if col == 1 else NUM_FMT_SCI
            _write_data_cell(ws, row, col, v, even_row=even, num_fmt=fmt)
        row += 1

    # lignes α et R²
    for lbl, vt, vd in [
        (f"α (pente)", alpha_t, alpha_d),
        (f"R² ajustement", ra["r2_fit"].get("TBT", np.nan), ra["r2_fit"].get("DBD", np.nan)),
    ]:
        _write_header_cell(ws, row, 1, lbl, C_SECTION)
        _write_data_cell(ws, row, 2, float(vt) if not np.isnan(vt) else "N/A", bg=C_MEAN_ROW, num_fmt="0.0000")
        _write_data_cell(ws, row, 3, float(vd) if not np.isnan(vd) else "N/A", bg=C_MEAN_ROW, num_fmt="0.0000")
        row += 1
    row += 1

    # ── Section C : Décomposition MSE ─────────────────────────────────────────
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
    tc = ws.cell(row=row, column=1, value="Test 2 — Décomposition MSE = Biais² + Var/P")
    tc.fill = _fill(C_SECTION); tc.font = Font(bold=True, size=10, color="FFFFFF")
    tc.alignment = CENTER
    row += 1

    mse_hdrs = ["P",
                "Biais_TBT", "Biais²_TBT", "Var/P_TBT", "MSE_TBT", "VRF_TBT",
                "Biais_DBD", "Biais²_DBD", "Var/P_DBD", "MSE_DBD", "VRF_DBD"]
    mse_bgs  = [C_SECTION,
                C_SOBOL_HDR, C_SOBOL_HDR, C_SOBOL_HDR, C_SOBOL_HDR, C_SOBOL_HDR,
                C_MT_HDR,    C_MT_HDR,    C_MT_HDR,    C_MT_HDR,    C_MT_HDR]
    for col, (h, bg) in enumerate(zip(mse_hdrs, mse_bgs), 1):
        _write_header_cell(ws, row, col, h, bg)
    row += 1

    bias_t = np.array(conv["TBT"]["bias"])
    bias_d = np.array(conv["DBD"]["bias"])
    mse_t  = np.array(conv["TBT"]["mse"])
    mse_d  = np.array(conv["DBD"]["mse"])
    vrf_t  = np.array(conv["TBT"]["vrf"])
    vrf_d  = np.array(conv["DBD"]["vrf"])
    var_P_t = mse_t - np.array(conv["TBT"]["bias2"])
    var_P_d = mse_d - np.array(conv["DBD"]["bias2"])

    for k, P_sub in enumerate(P_arr):
        even = k % 2 == 0
        vals = [int(P_sub),
                bias_t[k], conv["TBT"]["bias2"][k], max(var_P_t[k], 0), mse_t[k], min(vrf_t[k], 999.0),
                bias_d[k], conv["DBD"]["bias2"][k], max(var_P_d[k], 0), mse_d[k], min(vrf_d[k], 999.0)]
        fmts = ["0", NUM_FMT_SCI, NUM_FMT_SCI, NUM_FMT_SCI, NUM_FMT_SCI, "0.00",
                      NUM_FMT_SCI, NUM_FMT_SCI, NUM_FMT_SCI, NUM_FMT_SCI, "0.00"]
        for col, (v, fmt) in enumerate(zip(vals, fmts), 1):
            _write_data_cell(ws, row, col, v, even_row=even, num_fmt=fmt)
        row += 1
    row += 1

    # ── Section D : Test KS ───────────────────────────────────────────────────
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=4)
    tc = ws.cell(row=row, column=1,
                 value="Test 3 — KS vs N(μ_anal, σ²_anal) à T_N")
    tc.fill = _fill(C_SECTION); tc.font = Font(bold=True, size=10, color="FFFFFF")
    tc.alignment = CENTER
    row += 1

    for col, (h, bg) in enumerate(
        [("Métrique", C_SECTION), ("TBT", C_SOBOL_HDR), ("DBD", C_MT_HDR),
         ("Vainqueur", C_ANAL)], 1
    ):
        _write_header_cell(ws, row, col, h, bg)
    row += 1

    ks = ra["ks"]
    ks_rows = [
        ("Statistique KS",  f"{ks['TBT']['stat']:.6f}",  f"{ks['DBD']['stat']:.6f}",
         "TBT" if ks["TBT"]["stat"] < ks["DBD"]["stat"] else "DBD"),
        ("p-value",         f"{ks['TBT']['pvalue']:.6f}", f"{ks['DBD']['pvalue']:.6f}", ""),
        ("Rejette H0 (5%)?",
         "Non" if ks["TBT"]["pvalue"] > 0.05 else "OUI",
         "Non" if ks["DBD"]["pvalue"] > 0.05 else "OUI", ""),
    ]
    for k, (lbl, vt, vd, win) in enumerate(ks_rows):
        even = k % 2 == 0
        _write_header_cell(ws, row, 1, lbl, C_SECTION if not even else "585858",
                           font=Font(bold=True, size=9, color="FFFFFF"))
        for col, v in [(2, vt), (3, vd), (4, win)]:
            bg = None
            if lbl == "Rejette H0 (5%)?":
                bg = C_DIFF_ZERO if v == "Non" else C_DIFF_NZ
            _write_data_cell(ws, row, col, v, even_row=even, bg=bg, num_fmt=None)
        row += 1
    row += 1

    # ── Section E : Bootstrap ─────────────────────────────────────────────────
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
    tc = ws.cell(row=row, column=1,
                 value=f"Test 4 — Bootstrap IC 95% sur Ratio SE_TBT/SE_DBD"
                       f"  ({ra['bootstrap']['n_boot']} répliques)")
    tc.fill = _fill(C_SECTION); tc.font = Font(bold=True, size=10, color="FFFFFF")
    tc.alignment = CENTER
    row += 1

    boot = ra["bootstrap"]
    boot_kv = [
        ("Ratio observé SE_TBT/SE_DBD", f"{boot['observed_ratio']:.6f}"),
        ("IC 95% — borne inférieure",    f"{boot['ci_lo']:.6f}"),
        ("IC 95% — borne supérieure",    f"{boot['ci_hi']:.6f}"),
        ("IC inclut 1.0 ?",              "Oui" if boot["ci_lo"] <= 1.0 <= boot["ci_hi"] else "Non"),
        ("Conclusion",                   "Non significatif" if boot["ci_lo"] <= 1.0 <= boot["ci_hi"]
                                         else "Significatif"),
    ]
    for k, (key, val) in enumerate(boot_kv):
        even = k % 2 == 0
        _write_header_cell(ws, row, 1, key, C_SECTION if not even else "585858",
                           font=Font(bold=True, size=9, color="FFFFFF"))
        bg = (C_DIFF_ZERO if val in ("Oui", "Non significatif") else C_DIFF_NZ
              ) if key in ("IC inclut 1.0 ?", "Conclusion") else None
        _write_data_cell(ws, row, 2, val, even_row=even, bg=bg, num_fmt=None)
        row += 1

    # Colonne de ratios bruts (pour graphique Excel)
    _write_header_cell(ws, row, 1, "Ratios bootstrap (données brutes)", C_SECTION)
    row += 1
    for k, v in enumerate(boot["boot_ratios"]):
        ws.cell(row=row + k, column=1, value=round(float(v), 6)).font = Font(size=8)
    row += len(boot["boot_ratios"]) + 1

    # ── Section F : Verdict ───────────────────────────────────────────────────
    score    = ra["verdict"]["score"]
    overall  = (max(score, key=score.get)
                if score["TBT"] != score["DBD"] else "Équivalent")
    sig_lbl  = ("significative" if ra["verdict"]["ratio_sig"] else "NON significative")
    verdict_txt = (f"VERDICT : {overall} domine sur {max(score.values())}/4 tests"
                   f" — différence {sig_lbl} (bootstrap CI)")
    verdict_bg  = (C_ANAL if overall == "DBD" else
                   C_MT_HDR if overall == "TBT" else C_SOBOL_HDR)

    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
    vc = ws.cell(row=row, column=1, value=verdict_txt)
    vc.fill = _fill(verdict_bg)
    vc.font = Font(bold=True, size=11, color="FFFFFF")
    vc.alignment = CENTER
    ws.row_dimensions[row].height = 22

    _freeze(ws, 3, 1)
    for col in range(1, 13):
        ws.column_dimensions[get_column_letter(col)].width = 18


# =============================================================================
# Point d'entrée principal
# =============================================================================

def export_excel(
    Z_tbt:     np.ndarray,
    Z_dbd:     np.ndarray,
    paths_tbt: np.ndarray,
    paths_dbd: np.ndarray,
    r_tbt:     np.ndarray,
    r_dbd:     np.ndarray,
    conv:      dict,
    dates:     np.ndarray,
    D:         int,
    r0:        float,
    mean_anal: np.ndarray,
    var_anal:  np.ndarray,
    model_info: dict,
    sim_info:   dict,
    ra:         dict | None = None,
    P_print:   int = 30,
    filename:  str = "simulation_tbt_vs_dbd.xlsx",
) -> str:
    """
    Génère le fichier Excel de comparaison TBT vs DBD.

    Parameters
    ----------
    Z_tbt, Z_dbd  : matrices P × 3N des aléas normaux
    paths_tbt/dbd : P × N × 3 valeurs des facteurs
    r_tbt, r_dbd  : P × N taux court
    conv          : dict de convergence (issu de convergence_study)
    dates         : N dates en années
    D             : dimension Sobol
    r0            : shift déterministe
    mean_anal     : N valeurs analytiques de la moyenne
    var_anal      : N valeurs analytiques de la variance
    model_info    : dict de métadonnées modèle (pour la légende)
    sim_info      : dict de métadonnées simulation
    P_print       : nombre de lignes à afficher (défaut 30)
    filename      : chemin du fichier de sortie

    Returns
    -------
    filename (str)
    """
    N       = len(dates)
    P       = r_tbt.shape[0]
    P_print = min(P_print, P)
    std_anal = np.sqrt(var_anal)

    # Vraies valeurs analytiques à T_N
    true_mean = float(r0)
    true_var  = float(var_anal[-1])

    wb = Workbook()
    wb.remove(wb.active)   # supprime la feuille vide par défaut

    print("  [Excel] Onglet Légende...")
    _sheet_legende(wb, model_info, sim_info)

    print("  [Excel] Onglet Z_Comparaison...")
    _sheet_z_comparaison(wb, Z_tbt, Z_dbd, N, D, dates, P_print)

    print("  [Excel] Onglet Z_TBT...")
    _sheet_z_full(wb, Z_tbt, "Z_TBT", N, D, dates, P_print, diff_mode=False)

    print("  [Excel] Onglet Z_DBD...")
    _sheet_z_full(wb, Z_dbd, "Z_DBD", N, D, dates, P_print, diff_mode=False)

    print("  [Excel] Onglet Z_Diff...")
    _sheet_z_full(wb, Z_tbt - Z_dbd, "Z_Diff", N, D, dates, P_print, diff_mode=True)

    print("  [Excel] Onglet Taux_TBT...")
    _sheet_taux(wb, r_tbt, "Taux_TBT", dates, P_print, mean_anal, std_anal)

    print("  [Excel] Onglet Taux_DBD...")
    _sheet_taux(wb, r_dbd, "Taux_DBD", dates, P_print, mean_anal, std_anal)

    print("  [Excel] Onglet Facteurs_TBT...")
    _sheet_facteurs(wb, paths_tbt, "Facteurs_TBT", dates, P_print)

    print("  [Excel] Onglet Facteurs_DBD...")
    _sheet_facteurs(wb, paths_dbd, "Facteurs_DBD", dates, P_print)

    print("  [Excel] Onglet Stats_Date...")
    _sheet_stats(wb, r_tbt, r_dbd, dates, mean_anal, var_anal)

    print("  [Excel] Onglet Convergence...")
    _sheet_convergence(wb, conv, true_mean, true_var)

    if ra is not None:
        print("  [Excel] Onglet Analyse_Rigoureuse...")
        _sheet_analyse_rigoureuse(wb, conv, ra, true_mean, true_var)

    wb.save(filename)
    return filename
