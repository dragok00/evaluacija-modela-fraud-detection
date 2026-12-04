#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Nositelji autorskih prava: [ime i prezime kandidata], [ime i prezime mentora] i Fakultet strojarstva,
# računarstva i elektrotehnike Sveučilišta u Mostaru. Kod nije zaštićen i smije se slobodno koristiti.
"""
Izrada dodatnih slika za diplomski rad (teorijski dijagrami i dodatni grafovi rezultata).

Teorijske slike (sigmoida, mjere nečistoće, ROC prostor, shema ansambala, tijek
eksperimenta) ne ovise o podacima. Slika usporedbe ROC i PR krivulje izrađena je na
simuliranim podacima, što je navedeno i na samoj slici. Grafovi troška i uparenih
bootstrap razlika izrađeni su iz spremljenih datoteka rezultata:
  rezultati/predikcije_test.csv  (izlaz skripte evaluacija_modela.py)
  rezultati/dodatna_analiza.csv  (izlaz skripte dodatna_analiza.py)

Pokretanje:
  python izrada_slika.py --rezultati rezultati --izlaz rezultati/slike_rad
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

BOJE = {"lr": "#1f77b4", "dt": "#ff7f0e", "rf": "#2ca02c", "xgb": "#d62728"}
NAZIVI = {"lr": "Logistička regresija", "dt": "Stablo odlučivanja", "rf": "Slučajne šume", "xgb": "XGBoost"}
SIVA = "#666666"


def postavke():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#dddddd", "grid.linewidth": 0.6, "legend.frameon": False,
        "axes.formatter.use_locale": False,
    })


def zarez(ax, os="both", dec=1):
    """Decimalni zarez na osima (hrvatski pravopis)."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.{dec}f}".replace(".", ","))
    if os in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if os in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


def spremi(fig, mapa, ime):
    fig.tight_layout()
    fig.savefig(mapa / ime, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("spremljeno:", mapa / ime)


# ---------------------------------------------------------------- teorijske slike
def slika_sigmoida(mapa):
    z = np.linspace(-8, 8, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(z, 1 / (1 + np.exp(-z)), color=BOJE["lr"], lw=2, label=r"$\sigma(z) = 1/(1+e^{-z})$")
    ax.axhline(0.5, color=SIVA, ls="--", lw=1)
    ax.axvline(0, color=SIVA, ls=":", lw=1)
    ax.annotate("prag 0,5 odgovara\n" + r"$\mathbf{w}^{\top}\mathbf{x}+b=0$", xy=(0, 0.5), xytext=(1.6, 0.22),
                arrowprops=dict(arrowstyle="->", color=SIVA), fontsize=9)
    ax.set_xlabel(r"$z = \mathbf{w}^{\top}\mathbf{x} + b$")
    ax.set_ylabel(r"$\hat{p}(\mathbf{x})$")
    ax.set_ylim(-0.03, 1.03)
    zarez(ax, "y")
    ax.legend(loc="upper left")
    spremi(fig, mapa, "sigmoida.png")


def slika_necistoca(mapa):
    p = np.linspace(0.0005, 0.9995, 500)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(p, 1 - p**2 - (1 - p)**2, color=BOJE["lr"], lw=2, label="Ginijev indeks")
    ax.plot(p, -(p * np.log2(p) + (1 - p) * np.log2(1 - p)), color=BOJE["xgb"], lw=2, label="entropija (bit)")
    ax.plot(p, 1 - np.maximum(p, 1 - p), color=BOJE["rf"], lw=2, ls="--", label="pogreška klasifikacije")
    ax.axvline(0.00173, color=SIVA, ls=":", lw=1)
    ax.text(0.03, 0.9, "udio prijevara\nu cijelom skupu", fontsize=8.5, color=SIVA)
    ax.set_xlabel(r"udio pozitivne klase u čvoru $\hat{p}$")
    ax.set_ylabel("nečistoća čvora")
    zarez(ax)
    ax.legend(loc="upper right")
    spremi(fig, mapa, "mjere_necistoce.png")


def _kutija(ax, x, y, s, v, tekst, boja="#f2f2f2", rub="#444444", fs=8.5):
    ax.add_patch(FancyBboxPatch((x - s / 2, y - v / 2), s, v, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc=boja, ec=rub, lw=1, clip_on=False))
    ax.text(x, y, tekst, ha="center", va="center", fontsize=fs)


def _strelica(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color="#444444", lw=1, zorder=5))


def slika_ansambli(mapa):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax in (a1, a2):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # bagging / slučajne šume
    a1.set_title("Bagging i slučajne šume (paralelno)")
    _kutija(a1, 0.5, 0.9, 0.5, 0.1, r"skup za učenje $\mathcal{D}$")
    xs = [0.15, 0.38, 0.62, 0.85]
    lab = [r"$\mathcal{D}_1$", r"$\mathcal{D}_2$", r"$\dots$", r"$\mathcal{D}_B$"]
    for x, l in zip(xs, lab):
        _strelica(a1, (0.5, 0.85), (x, 0.70))
        _kutija(a1, x, 0.64, 0.17, 0.1, "bootstrap\n" + l, fs=8)
        _strelica(a1, (x, 0.59), (x, 0.46))
        _kutija(a1, x, 0.40, 0.17, 0.1, "stablo" if l != r"$\dots$" else r"$\dots$", boja="#e3eefa")
        _strelica(a1, (x, 0.35), (0.5, 0.2))
    _kutija(a1, 0.5, 0.13, 0.6, 0.14, "usrednjavanje procjena\n" + r"$\hat{p}_{bag}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} \hat{p}_b(\mathbf{x})$", boja="#fde8e8")
    # boosting
    a2.set_title("Pojačavanje (slijedno)")
    ys = [0.86, 0.62, 0.38]
    rez = ["reziduali od $F_0$", "reziduali od $F_1$", "reziduali od $F_{M-1}$"]
    st = ["stablo $f_1$", "stablo $f_2$", "stablo $f_M$"]
    for i, y in enumerate(ys):
        _kutija(a2, 0.25, y, 0.34, 0.11, rez[i], fs=8)
        _strelica(a2, (0.42, y), (0.55, y))
        _kutija(a2, 0.7, y, 0.3, 0.11, st[i], boja="#e3eefa")
        if i < 2:
            _strelica(a2, (0.62, y - 0.06), (0.33, ys[i + 1] + 0.06))
    _strelica(a2, (0.7, 0.325), (0.7, 0.2))
    _kutija(a2, 0.6, 0.13, 0.55, 0.12, r"$F_M = F_0 + \eta\sum_{m=1}^{M} f_m$", boja="#fde8e8")
    spremi(fig, mapa, "bagging_i_pojacavanje.png")


def slika_roc_prostor(mapa):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    x = np.linspace(0, 1, 200)
    ax.plot(x, x, color=SIVA, ls="--", lw=1, label="nasumično pogađanje")
    ax.plot(x, 1 - (1 - x) ** 4, color=BOJE["lr"], lw=2, label="primjer ROC krivulje")
    tocke = {(0, 0): "(0, 0) uvijek negativno", (1, 1): "(1, 1) uvijek pozitivno",
             (0, 1): "(0, 1) savršen klasifikator", (0.3, 0.3): "slučajno, 30 % pozitivnih",
             (0.7, 0.35): "gore od slučajnog"}
    for (fx, ty), t in tocke.items():
        ax.plot(fx, ty, "o", color="k", ms=6, zorder=3)
        dx, ha = (0.03, "left") if fx < 0.9 else (-0.03, "right")
        dy = -0.05 if ty > 0.95 else 0.03
        ax.text(fx + dx, ty + dy, t, fontsize=8.5, ha=ha)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("stopa lažno pozitivnih (FPR)")
    ax.set_ylabel("stopa stvarno pozitivnih (TPR, odziv)")
    zarez(ax)
    ax.legend(loc="lower right")
    spremi(fig, mapa, "roc_prostor.png")


def slika_roc_pr_simulacija(mapa, seed=42):
    rng = np.random.default_rng(seed)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))
    scenariji = [("uravnoteženo (1 : 1)", 2000, 2000, BOJE["lr"], "-"),
                 ("neuravnoteženo (1 : 578)", 200, 115600, BOJE["xgb"], "--")]
    for naziv, p, n, boja, ls in scenariji:
        y = np.r_[np.ones(p), np.zeros(n)]
        s = np.r_[rng.normal(2.5, 1, p), rng.normal(0, 1, n)]
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        a1.plot(fpr, tpr, color=boja, ls=ls, lw=1.8, label=naziv)
        a2.plot(rc, pr, color=boja, ls=ls, lw=1.8, label=naziv)
        a2.axhline(p / (p + n), color=boja, ls=":", lw=1)
    a1.plot([0, 1], [0, 1], color=SIVA, ls=":", lw=1)
    a1.set_title("ROC krivulja"); a1.set_xlabel("FPR"); a1.set_ylabel("TPR (odziv)")
    a2.set_title("Krivulja preciznost–odziv"); a2.set_xlabel("odziv"); a2.set_ylabel("preciznost")
    for ax in (a1, a2):
        zarez(ax); ax.legend(loc="lower right" if ax is a1 else "center right")
    fig.text(0.5, -0.02, "Simulirani podaci: isti model (procjene pozitivnih ~ N(2,5; 1), negativnih ~ N(0; 1)) "
             "na dva skupa s različitim omjerom klasa.", ha="center", fontsize=8.5, color=SIVA)
    spremi(fig, mapa, "roc_i_pr_simulacija.png")


def slika_distribucija(mapa):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    vr = [284315, 492]
    ax.barh(["prijevare (1)", "legitimne (0)"][::-1], vr, color=[SIVA, BOJE["xgb"]], height=0.5)
    for i, v in enumerate(vr):
        ax.text(v + 3000, i, f"{v:,}".replace(",", ".") + (" (99,83 %)" if i == 0 else " (0,17 %)"),
                va="center", fontsize=9)
    ax.set_xlim(0, 360000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.set_xlabel("broj transakcija")
    ax.grid(axis="y", visible=False)
    spremi(fig, mapa, "distribucija_klasa.png")


def slika_tijek(mapa):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    y1, y2 = 0.78, 0.22
    _kutija(ax, 0.08, y1, 0.13, 0.2, "creditcard.csv\n284.807 transakcija\n492 prijevare", fs=8)
    _kutija(ax, 0.27, y1, 0.14, 0.2, "stratificirana\npodjela 80 : 20\n(seed 42)", fs=8)
    _kutija(ax, 0.46, y1, 0.14, 0.2, "skup za učenje\n227.845 transakcija\n394 prijevare", boja="#e3eefa", fs=8)
    _kutija(ax, 0.79, y1, 0.3, 0.26, "cjevovod: RobustScaler → [SMOTE] → model\n(LR, stablo, slučajne šume, XGBoost)\n"
            "stratificirana 5-struka unakrsna validacija\nslučajno pretraživanje, kriterij AP", boja="#e3eefa", fs=8)
    _kutija(ax, 0.27, y2, 0.14, 0.2, "skup za testiranje\n56.962 transakcije\n98 prijevara", boja="#fde8e8", fs=8)
    _kutija(ax, 0.53, y2, 0.22, 0.24, "završno vrednovanje:\nmatrice zabune (prag 0,5 i\noptimalni prag), ROC-AUC, AP,\n"
            "bootstrap intervali, trošak", boja="#fde8e8", fs=8)
    _kutija(ax, 0.84, y2, 0.2, 0.2, "konačni model\n+ prag prema F1 iz\npredikcija izvan preklopa", boja="#e3eefa", fs=8)
    _strelica(ax, (0.155, y1), (0.19, y1))
    _strelica(ax, (0.35, y1), (0.38, y1))
    _strelica(ax, (0.54, y1), (0.63, y1))
    _strelica(ax, (0.27, y1 - 0.11), (0.27, y2 + 0.11))
    _strelica(ax, (0.35, y2), (0.41, y2))
    _strelica(ax, (0.84, y1 - 0.14), (0.84, y2 + 0.11))
    _strelica(ax, (0.73, y2), (0.65, y2))
    ax.text(0.13, 0.5, "skup za testiranje ne\nkoristi se do završnog\nvrednovanja", fontsize=8, color=SIVA, ha="center", va="center")
    spremi(fig, mapa, "tijek_eksperimenta.png")


# ---------------------------------------------------------------- grafovi rezultata
def slika_trosak(mapa, rez):
    df = pd.read_csv(rez / "predikcije_test.csv")
    y = df["y_test"].to_numpy()
    pragovi = np.logspace(-4, 0, 400)
    fig, osi = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, r in zip(osi, (10, 100)):
        for stupac, ls in (("xgb_tezine", "-"), ("rf_smote", "--"), ("lr_smote", "-.")):
            s = df[stupac].to_numpy()
            c = [np.sum((s >= t) & (y == 0)) + r * np.sum((s < t) & (y == 1)) for t in pragovi]
            m, strat = stupac.split("_")
            ax.plot(pragovi, c, color=BOJE[m], ls=ls, lw=1.6,
                    label=f"{NAZIVI[m]} ({'težine klasa' if strat == 'tezine' else 'SMOTE'})")
        ax.axvline(1 / (1 + r), color=SIVA, ls=":", lw=1)
        ax.axvline(0.5, color=SIVA, ls="--", lw=1)
        ax.text(1 / (1 + r) * 1.1, 0.97, r"$t^{*}$", transform=ax.get_xaxis_transform(), fontsize=9)
        ax.text(0.55, 0.97, "0,5", transform=ax.get_xaxis_transform(), fontsize=9)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"omjer troškova r = {r}")
        ax.set_xlabel("prag odlučivanja (logaritamska skala)")
        ax.set_ylabel(r"ukupni trošak $C = FP + r \cdot FN$")
    fig.legend(*osi[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    spremi(fig, mapa, "trosak_prag.png")


def slika_razlike(mapa, rez):
    d = pd.read_csv(rez / "dodatna_analiza.csv")
    d = d[~((d.model == "XGBoost") & (d.strategija == "težine klasa"))].reset_index(drop=True)
    kljuc = {v: k for k, v in NAZIVI.items()}
    oznake = [f"{m} ({s})" for m, s in zip(d.model, d.strategija)]
    yy = np.arange(len(d))[::-1]
    fig, osi = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, mjera, naslov in zip(osi, ("AUC", "AP"), ("razlika ROC-AUC", "razlika AP")):
        sr = d[f"razlika_{mjera}_prema_najboljem"]
        lo, hi = d[f"razlika_{mjera}_ip_donja"], d[f"razlika_{mjera}_ip_gornja"]
        for i in range(len(d)):
            b = BOJE[kljuc[d.model[i]]]
            ax.plot([lo[i], hi[i]], [yy[i], yy[i]], color=b, lw=2)
            ax.plot(sr[i], yy[i], "o", color=b, ms=7, mec="white", mew=1.5)
        ax.axvline(0, color="k", lw=1)
        ax.set_title(naslov + " prema XGBoostu (težine klasa)")
        ax.set_xlim(-0.24, 0.03)
        zarez(ax, "x", 2)
        ax.grid(axis="y", visible=False)
    osi[0].set_yticks(yy, oznake)
    spremi(fig, mapa, "bootstrap_razlike.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rezultati", type=Path, default=Path("rezultati"))
    ap.add_argument("--izlaz", type=Path, default=Path("rezultati/slike_rad"))
    args = ap.parse_args()
    args.izlaz.mkdir(parents=True, exist_ok=True)
    postavke()
    slika_sigmoida(args.izlaz)
    slika_necistoca(args.izlaz)
    slika_ansambli(args.izlaz)
    slika_roc_prostor(args.izlaz)
    slika_roc_pr_simulacija(args.izlaz)
    slika_distribucija(args.izlaz)
    slika_tijek(args.izlaz)
    slika_trosak(args.izlaz, args.rezultati)
    slika_razlike(args.izlaz, args.rezultati)


if __name__ == "__main__":
    main()
