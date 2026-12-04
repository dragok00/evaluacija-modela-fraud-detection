#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Nositelji autorskih prava: [ime i prezime kandidata], [ime i prezime mentora] i Fakultet strojarstva,
# računarstva i elektrotehnike Sveučilišta u Mostaru. Kod nije zaštićen i smije se slobodno koristiti.
"""
Evaluacija modela strojnog učenja na skupu Credit Card Fraud Detection (Kaggle).

Praktični dio diplomskog rada "Evaluacija modela strojnog učenja s naglaskom na
metrike točnosti, preciznosti, odziva i ROC krivulje".

Tijek rada (prati 4. poglavlje rada):
  1. učitavanje skupa creditcard.csv i osnovni opis (neuravnoteženost klasa),
  2. stratificirana podjela 80/20 na skup za učenje i skup za testiranje,
  3. skaliranje značajki Time i Amount (V1–V28 su već rezultat PCA),
  4. strategije za neuravnotežene klase:
       - "tezine": težine klasa (class_weight="balanced"; scale_pos_weight za XGBoost),
       - "smote":  SMOTE unutar cjevovoda, tj. samo na podacima za učenje svakog preklopa,
  5. učenje četiriju modela (logistička regresija, stablo odlučivanja, slučajne šume,
     XGBoost) uz optimizaciju hiperparametara stratificiranom k-strukom unakrsnom
     validacijom (kriterij: prosječna preciznost, AP),
  6. izbor optimalnog praga prema mjeri F1 na predikcijama izvan preklopa (out-of-fold)
     na skupu za učenje, bez korištenja skupa za testiranje,
  7. vrednovanje na skupu za testiranje: matrice zabune, točnost, preciznost, odziv,
     specifičnost, F1, MCC, balansirana točnost, ROC-AUC i AP s bootstrap intervalima
     pouzdanosti, pri pragu 0,5 i pri optimalnom pragu,
  8. spremanje tablica (CSV, JSON) i grafova (PNG, 300 DPI).

Pokretanje:
  python evaluacija_modela.py --podaci creditcard.csv
  python evaluacija_modela.py --podaci creditcard.csv --strategije tezine --brzo
  python evaluacija_modela.py --demo            # probni rad na sintetičkim podacima

Potrebni paketi:
  pip install numpy pandas scikit-learn xgboost imbalanced-learn matplotlib
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # crtanje bez grafičkog sučelja
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

CILJ = "Class"
SKALIRANE = ["Time", "Amount"]
NAZIVI_MODELA = {
    "lr": "Logistička regresija",
    "dt": "Stablo odlučivanja",
    "rf": "Slučajne šume",
    "xgb": "XGBoost",
}
NAZIVI_STRATEGIJA = {"tezine": "težine klasa", "smote": "SMOTE"}
BOJE = {"lr": "#1f77b4", "dt": "#ff7f0e", "rf": "#2ca02c", "xgb": "#d62728"}


# ---------------------------------------------------------------------------
# 1. Podaci
# ---------------------------------------------------------------------------
def ucitaj_podatke(putanja: Path) -> pd.DataFrame:
    df = pd.read_csv(putanja)
    ocekivani = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", CILJ]
    nedostaju = [s for s in ocekivani if s not in df.columns]
    if nedostaju:
        raise ValueError(f"U datoteci nedostaju stupci: {nedostaju}")
    return df[ocekivani]


def sinteticki_podaci(n: int = 60_000, udio_poz: float = 0.005, seed: int = 42) -> pd.DataFrame:
    """Sintetički skup istog oblika kao creditcard.csv, samo za provjeru da skripta radi."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n, n_features=28, n_informative=10, n_redundant=4,
        weights=[1 - udio_poz], class_sep=1.2, flip_y=0.0, random_state=seed,
    )
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_792, n)).round())
    df["Amount"] = np.round(rng.lognormal(3.0, 1.5, n), 2)
    df[CILJ] = y
    return df


def opis_skupa(df: pd.DataFrame) -> dict:
    n = len(df)
    n_poz = int(df[CILJ].sum())
    return {
        "broj_transakcija": n,
        "broj_prijevara": n_poz,
        "broj_legitimnih": n - n_poz,
        "udio_prijevara_posto": round(100 * n_poz / n, 4),
        "omjer_neuravnotezenosti": round((n - n_poz) / max(n_poz, 1), 1),
        "nedostajuce_vrijednosti": int(df.isna().sum().sum()),
        "duplikati": int(df.duplicated().sum()),
    }


# ---------------------------------------------------------------------------
# 2. Modeli i prostori hiperparametara
# ---------------------------------------------------------------------------
def predobrada() -> ColumnTransformer:
    # RobustScaler (medijan i interkvartilni raspon) jer Amount ima izrazito
    # asimetričnu razdiobu s ekstremnim vrijednostima. V1–V28 ostaju nepromijenjene.
    return ColumnTransformer(
        [("skaliranje", RobustScaler(), SKALIRANE)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def definicije_modela(strategija: str, omjer_neg_poz: float, seed: int, brzo: bool):
    """Vraća rječnik {kratica: (procjenitelj, prostor_hiperparametara)}."""
    tezine = "balanced" if strategija == "tezine" else None
    spw = omjer_neg_poz if strategija == "tezine" else 1.0

    modeli = {
        "lr": (
            LogisticRegression(max_iter=5000, class_weight=tezine, random_state=seed),
            {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
        ),
        "dt": (
            DecisionTreeClassifier(class_weight=tezine, random_state=seed),
            {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [4, 6, 8, 10, 12, None],
                "clf__min_samples_leaf": [1, 5, 20, 50],
                "clf__ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
            },
        ),
        "rf": (
            # max_samples=0.3: svako stablo uči na bootstrap uzorku od 30 % primjera.
            # To ubrzava učenje oko tri puta i dodatno dekorelira stabla (v. 2.4.1).
            RandomForestClassifier(
                class_weight="balanced_subsample" if tezine else None,
                max_samples=0.3, max_features="sqrt", n_jobs=1, random_state=seed,
            ),
            {
                "clf__n_estimators": [100] if brzo else [150, 300],
                "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": [1, 3, 5],
            },
        ),
        "xgb": (
            XGBClassifier(
                objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                scale_pos_weight=spw, n_jobs=1, random_state=seed, verbosity=0,
            ),
            {
                "clf__n_estimators": [200] if brzo else [300, 600],
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [3, 4, 6],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
                "clf__min_child_weight": [1, 5],
                "clf__reg_lambda": [1.0, 5.0],
            },
        ),
    }
    return modeli


def cjevovod(procjenitelj, strategija: str, seed: int):
    koraci = [("predobrada", predobrada())]
    if strategija == "smote":
        # Manjinska klasa nadopunjuje se do 10 % većinske. SMOTE je dio cjevovoda,
        # pa se tijekom unakrsne validacije primjenjuje samo na preklope za učenje.
        koraci.append(("smote", SMOTE(sampling_strategy=0.1, k_neighbors=5, random_state=seed)))
    koraci.append(("clf", procjenitelj))
    return ImbPipeline(koraci)


# ---------------------------------------------------------------------------
# 3. Metrike
# ---------------------------------------------------------------------------
def metrike_pri_pragu(y, p, prag: float) -> dict:
    y_hat = (p >= prag).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    return {
        "prag": prag,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "tocnost": accuracy_score(y, y_hat),
        "preciznost": precision_score(y, y_hat, zero_division=0),
        "odziv": recall_score(y, y_hat, zero_division=0),
        "specificnost": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1": f1_score(y, y_hat, zero_division=0),
        "MCC": matthews_corrcoef(y, y_hat),
        "balansirana_tocnost": balanced_accuracy_score(y, y_hat),
    }


def bootstrap_ip(y, p, n_boot: int, seed: int, alfa: float = 0.05) -> dict:
    """Stratificirani bootstrap 95 % intervala pouzdanosti za ROC-AUC i AP.
    Pozitivni i negativni primjeri uzorkuju se zasebno, pa svaki uzorak zadržava
    izvorni broj prijevara."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    poz = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    auc, ap = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(poz, poz.size), rng.choice(neg, neg.size)])
        auc[b] = roc_auc_score(y[idx], p[idx])
        ap[b] = average_precision_score(y[idx], p[idx])
    q = [100 * alfa / 2, 100 * (1 - alfa / 2)]
    return {
        "ROC_AUC_ip_donja": np.percentile(auc, q[0]), "ROC_AUC_ip_gornja": np.percentile(auc, q[1]),
        "AP_ip_donja": np.percentile(ap, q[0]), "AP_ip_gornja": np.percentile(ap, q[1]),
    }


def optimalni_prag_f1(y, p) -> tuple[float, float]:
    """Prag koji maksimizira F1 na zadanim (out-of-fold) predikcijama."""
    prec, rec, pragovi = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]  # zadnja točka nema pripadni prag
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    i = int(np.argmax(f1))
    return float(pragovi[i]), float(f1[i])


# ---------------------------------------------------------------------------
# 4. Grafovi
# ---------------------------------------------------------------------------
def postavke_grafova():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
    })


def graf_roc(rez: dict, y_test, strategija: str, mapa: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for k, r in rez.items():
        fpr, tpr, _ = roc_curve(y_test, r["p_test"])
        oznaka = f"{NAZIVI_MODELA[k]} (AUC = {r['ROC_AUC']:.4f})"
        ax1.plot(fpr, tpr, color=BOJE[k], lw=1.6, label=oznaka)
        ax2.plot(fpr, tpr, color=BOJE[k], lw=1.6, label=NAZIVI_MODELA[k])
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Slučajni klasifikator")
    ax1.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Stopa lažno pozitivnih (FPR)",
            ylabel="Stopa stvarno pozitivnih (TPR, odziv)", title="ROC krivulje")
    ax1.legend(loc="lower right", fontsize=8)
    ax2.set(xlim=(0, 0.01), ylim=(0, 1.01), xlabel="Stopa lažno pozitivnih (FPR)",
            ylabel="Stopa stvarno pozitivnih (TPR, odziv)",
            title="Uvećano područje FPR ≤ 0,01")
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Skup za testiranje, strategija: {NAZIVI_STRATEGIJA[strategija]}")
    fig.savefig(mapa / f"roc_krivulje_{strategija}.png")
    plt.close(fig)


def graf_pr(rez: dict, y_test, strategija: str, mapa: Path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    osnovica = float(np.mean(y_test))
    for k, r in rez.items():
        prec, rec, _ = precision_recall_curve(y_test, r["p_test"])
        ax.step(rec, prec, where="post", color=BOJE[k], lw=1.6,
                label=f"{NAZIVI_MODELA[k]} (AP = {r['AP']:.4f})")
        m = r["opt"]
        ax.plot(m["odziv"], m["preciznost"], "o", color=BOJE[k], ms=6, mec="k")
    ax.axhline(osnovica, color="k", ls="--", lw=1,
               label=f"Slučajni klasifikator (P/(P+N) = {osnovica:.4f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Odziv", ylabel="Preciznost",
           title=f"Krivulje preciznost–odziv ({NAZIVI_STRATEGIJA[strategija]})")
    ax.legend(loc="lower left", fontsize=8)
    ax.text(0.99, 0.99, "• optimalni prag prema F1", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    fig.savefig(mapa / f"pr_krivulje_{strategija}.png")
    plt.close(fig)


def graf_matrice(rez: dict, kljuc: str, naslov: str, datoteka: Path):
    fig, osi = plt.subplots(1, len(rez), figsize=(4 * len(rez), 4))
    osi = np.atleast_1d(osi)
    for ax, (k, r) in zip(osi, rez.items()):
        m = r[kljuc]
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        # boja prema udjelu unutar retka (stvarne klase), da bi rijetka klasa bila vidljiva
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n({100 * norm[i, j]:.1f} %)".replace(".", ","),
                        ha="center", va="center", fontsize=10,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Legitimna", "Prijevara"])
        ax.set_yticks([0, 1], ["Legitimna", "Prijevara"])
        ax.set_xlabel("Predviđena klasa")
        ax.set_ylabel("Stvarna klasa")
        ax.set_title(f"{NAZIVI_MODELA[k]}\nprag = {m['prag']:.3f}".replace(".", ","), fontsize=10)
        ax.grid(False)
    fig.suptitle(naslov)
    fig.tight_layout()
    fig.savefig(datoteka)
    plt.close(fig)


def graf_prag(rez: dict, y_test, strategija: str, mapa: Path):
    fig, osi = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (k, r) in zip(osi.ravel(), rez.items()):
        prec, rec, pr = precision_recall_curve(y_test, r["p_test"])
        prec, rec = prec[:-1], rec[:-1]
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
        ax.plot(pr, prec, label="Preciznost")
        ax.plot(pr, rec, label="Odziv")
        ax.plot(pr, f1, label="F1", color="k", lw=1)
        ax.axvline(0.5, color="grey", ls=":", lw=1, label="prag 0,5")
        ax.axvline(r["opt"]["prag"], color="red", ls="--", lw=1, label="optimalni prag (CV)")
        ax.set_title(NAZIVI_MODELA[k], fontsize=10)
        ax.set_xlim(0, 1)
    for ax in osi[-1]:
        ax.set_xlabel("Prag odlučivanja")
    for ax in osi[:, 0]:
        ax.set_ylabel("Vrijednost mjere")
    osi[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Ovisnost preciznosti, odziva i F1 o pragu ({NAZIVI_STRATEGIJA[strategija]})")
    fig.tight_layout()
    fig.savefig(mapa / f"prag_odlucivanja_{strategija}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Glavni tijek
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--podaci", type=Path, default=Path("creditcard.csv"), help="putanja do creditcard.csv")
    ap.add_argument("--izlaz", type=Path, default=Path("rezultati"), help="mapa za rezultate")
    ap.add_argument("--strategije", nargs="+", default=["tezine", "smote"], choices=["tezine", "smote"])
    ap.add_argument("--modeli", nargs="+", default=list(NAZIVI_MODELA), choices=list(NAZIVI_MODELA))
    ap.add_argument("--k", type=int, default=5, help="broj preklopa unakrsne validacije")
    ap.add_argument("--n-iter", type=int, default=12, help="broj kombinacija u slučajnom pretraživanju")
    ap.add_argument("--n-boot", type=int, default=1000, help="broj bootstrap uzoraka")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=-1, help="broj paralelnih procesa (-1 = sve jezgre)")
    ap.add_argument("--brzo", action="store_true", help="manji prostor pretraživanja (za brzu provjeru)")
    ap.add_argument("--demo", action="store_true", help="koristi sintetičke podatke umjesto creditcard.csv")
    args = ap.parse_args()

    np.random.seed(args.seed)
    postavke_grafova()
    args.izlaz.mkdir(parents=True, exist_ok=True)
    (args.izlaz / "slike").mkdir(exist_ok=True)
    t0 = time.time()

    # 1. Učitavanje
    if args.demo:
        print("UPOZORENJE: koriste se SINTETIČKI podaci (--demo). Rezultati nisu rezultati rada.")
        df = sinteticki_podaci(seed=args.seed)
    else:
        df = ucitaj_podatke(args.podaci)
    opis = opis_skupa(df)
    print("\n=== Opis skupa podataka ===")
    for k, v in opis.items():
        print(f"  {k}: {v}")

    X = df.drop(columns=[CILJ])
    y = df[CILJ].astype(int)

    # 2. Stratificirana podjela 80/20
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )
    podjela = {
        "ucenje_n": len(y_tr), "ucenje_prijevare": int(y_tr.sum()),
        "test_n": len(y_te), "test_prijevare": int(y_te.sum()),
    }
    print("\n=== Stratificirana podjela 80/20 ===")
    for k, v in podjela.items():
        print(f"  {k}: {v}")
    omjer = float((y_tr == 0).sum() / (y_tr == 1).sum())

    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
    svi_redovi, hiperparametri, predikcije = [], {}, {"y_test": y_te.to_numpy()}

    for strategija in args.strategije:
        print(f"\n##### Strategija: {NAZIVI_STRATEGIJA[strategija]} #####")
        modeli = definicije_modela(strategija, omjer, args.seed, args.brzo)
        rez = {}
        for k in args.modeli:
            procjenitelj, prostor = modeli[k]
            ts = time.time()
            n_komb = int(np.prod([len(v) for v in prostor.values()]))
            # Slučajne šume najsporiji su model, pa se za njih ispituje najviše 6 kombinacija.
            n_iter = min(args.n_iter, n_komb, 6 if k == "rf" else n_komb)
            print(f"\n>>> {NAZIVI_MODELA[k]}: {n_iter} kombinacija x {args.k} preklopa "
                  f"+ {args.k} učenja za izbor praga ...", flush=True)
            pretraga = RandomizedSearchCV(
                cjevovod(procjenitelj, strategija, args.seed), prostor,
                n_iter=n_iter, scoring="average_precision",
                cv=skf, n_jobs=args.n_jobs, refit=True, random_state=args.seed,
                return_train_score=False, verbose=1,
            )
            pretraga.fit(X_tr, y_tr)
            najbolji = pretraga.best_estimator_

            # Out-of-fold predikcije na skupu za učenje -> izbor praga bez testnog skupa
            p_oof = cross_val_predict(clone(najbolji), X_tr, y_tr, cv=skf,
                                      method="predict_proba", n_jobs=args.n_jobs)[:, 1]
            prag_opt, f1_oof = optimalni_prag_f1(y_tr.to_numpy(), p_oof)

            # Vrednovanje na skupu za testiranje
            p_te = najbolji.predict_proba(X_te)[:, 1]
            r = {
                "p_test": p_te,
                "ROC_AUC": roc_auc_score(y_te, p_te),
                "AP": average_precision_score(y_te, p_te),
                "pri_05": metrike_pri_pragu(y_te, p_te, 0.5),
                "opt": metrike_pri_pragu(y_te, p_te, prag_opt),
            }
            r.update(bootstrap_ip(y_te, p_te, args.n_boot, args.seed))
            rez[k] = r
            predikcije[f"{k}_{strategija}"] = p_te
            hiperparametri[f"{k}_{strategija}"] = {
                "najbolji_parametri": {p.replace("clf__", ""): v for p, v in pretraga.best_params_.items()},
                "AP_unakrsna_validacija": round(float(pretraga.best_score_), 5),
                "F1_oof_pri_optimalnom_pragu": round(f1_oof, 5),
                "optimalni_prag": round(prag_opt, 6),
            }
            for vrsta, m in (("0,5", r["pri_05"]), ("optimalni (F1, CV)", r["opt"])):
                svi_redovi.append({
                    "strategija": NAZIVI_STRATEGIJA[strategija], "model": NAZIVI_MODELA[k],
                    "vrsta_praga": vrsta, **m,
                    "ROC_AUC": r["ROC_AUC"], "ROC_AUC_ip_donja": r["ROC_AUC_ip_donja"],
                    "ROC_AUC_ip_gornja": r["ROC_AUC_ip_gornja"],
                    "AP": r["AP"], "AP_ip_donja": r["AP_ip_donja"], "AP_ip_gornja": r["AP_ip_gornja"],
                })

            m5, mo = r["pri_05"], r["opt"]
            print(f"\n--- {NAZIVI_MODELA[k]} ({time.time() - ts:.0f} s) ---")
            print(f"  najbolji parametri: {hiperparametri[f'{k}_{strategija}']['najbolji_parametri']}")
            print(f"  ROC-AUC = {r['ROC_AUC']:.4f}  [95 % IP: {r['ROC_AUC_ip_donja']:.4f} – {r['ROC_AUC_ip_gornja']:.4f}]")
            print(f"  AP      = {r['AP']:.4f}  [95 % IP: {r['AP_ip_donja']:.4f} – {r['AP_ip_gornja']:.4f}]")
            for naziv, m in (("prag 0,5", m5), (f"opt. prag {prag_opt:.6f}", mo)):
                print(f"  [{naziv}] matrica zabune [[TN FP] [FN TP]] = [[{m['TN']} {m['FP']}] [{m['FN']} {m['TP']}]]")
                print(f"     Acc={m['tocnost']:.5f}  P={m['preciznost']:.4f}  R={m['odziv']:.4f}  "
                      f"F1={m['F1']:.4f}  MCC={m['MCC']:.4f}  BA={m['balansirana_tocnost']:.4f}")
            # Međuspremanje nakon svakog modela, da se rezultati ne izgube ako se veza prekine
            spremi_rezultate(args, svi_redovi, predikcije, opis, podjela, hiperparametri, t0)

        # Grafovi za strategiju
        slike = args.izlaz / "slike"
        graf_roc(rez, y_te, strategija, slike)
        graf_pr(rez, y_te, strategija, slike)
        if len(rez) == 4:
            graf_prag(rez, y_te, strategija, slike)
        graf_matrice(rez, "pri_05", f"Matrice zabune pri pragu 0,5 ({NAZIVI_STRATEGIJA[strategija]})",
                     slike / f"matrice_zabune_prag05_{strategija}.png")
        graf_matrice(rez, "opt", f"Matrice zabune pri optimalnom pragu prema F1 ({NAZIVI_STRATEGIJA[strategija]})",
                     slike / f"matrice_zabune_optimalni_prag_{strategija}.png")

    tablica = spremi_rezultate(args, svi_redovi, predikcije, opis, podjela, hiperparametri, t0)

    print("\n=== Sažetak (skup za testiranje) ===")
    stupci = ["strategija", "model", "vrsta_praga", "prag", "tocnost", "preciznost",
              "odziv", "F1", "MCC", "ROC_AUC", "AP"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tablica[stupci].round(4).to_string(index=False))
    print(f"\nRezultati spremljeni u: {args.izlaz.resolve()}  (ukupno {time.time() - t0:.0f} s)")


def spremi_rezultate(args, svi_redovi, predikcije, opis, podjela, hiperparametri, t0):
    tablica = pd.DataFrame(svi_redovi)
    tablica.round(6).to_csv(args.izlaz / "metrike_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(predikcije).to_csv(args.izlaz / "predikcije_test.csv", index=False)
    meta = {
        "opis_skupa": opis, "podjela": podjela, "sinteticki_podaci": args.demo,
        "postavke": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "verzije": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                    "xgboost": xgboost.__version__, "matplotlib": matplotlib.__version__},
        "trajanje_s": round(time.time() - t0, 1),
        "modeli": hiperparametri,
    }
    with open(args.izlaz / "postavke_i_hiperparametri.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return tablica


if __name__ == "__main__":
    main()
