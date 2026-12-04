#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Nositelji autorskih prava: [ime i prezime kandidata], [ime i prezime mentora] i Fakultet strojarstva,
# računarstva i elektrotehnike Sveučilišta u Mostaru. Kod nije zaštićen i smije se slobodno koristiti.
"""
Dodatna analiza spremljenih predikcija (rezultati/predikcije_test.csv).

Ne uči modele ponovno. Na temelju procjena vjerojatnosti za skup za testiranje računa:
  1. ROC-AUC i AP sa stratificiranim bootstrap 95 % intervalima pouzdanosti (1.000 uzoraka),
  2. uparene bootstrap razlike u ROC-AUC i AP između svakog modela i najboljeg modela,
  3. odziv (TPR) pri niskim stopama lažno pozitivnih (FPR = 0,0001, 0,001 i 0,01),
  4. najveću preciznost uz odziv od barem 0,80,
  5. ukupni trošak pogrešaka pri pragu 0,5 i pri pragu t* = c_FP / (c_FP + c_FN)
     za omjere troškova c_FN / c_FP = 10, 50 i 100.

Pokretanje:
  python dodatna_analiza.py --predikcije rezultati/predikcije_test.csv --izlaz rezultati
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

NAZIVI = {"lr": "Logistička regresija", "dt": "Stablo odlučivanja", "rf": "Slučajne šume", "xgb": "XGBoost"}
STRAT = {"tezine": "težine klasa", "smote": "SMOTE"}


def bootstrap_indeksi(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    poz, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(poz, poz.size), rng.choice(neg, neg.size)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predikcije", type=Path, default=Path("rezultati/predikcije_test.csv"))
    ap.add_argument("--izlaz", type=Path, default=Path("rezultati"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.predikcije)
    y = df.pop("y_test").to_numpy()
    stupci = list(df.columns)
    P = {c: df[c].to_numpy() for c in stupci}

    # 1. i 2. Bootstrap (isti uzorci za sve modele, pa su razlike uparene)
    auc = {c: [] for c in stupci}
    apr = {c: [] for c in stupci}
    for idx in bootstrap_indeksi(y, args.n_boot, args.seed):
        for c in stupci:
            auc[c].append(roc_auc_score(y[idx], P[c][idx]))
            apr[c].append(average_precision_score(y[idx], P[c][idx]))
    auc = {c: np.array(v) for c, v in auc.items()}
    apr = {c: np.array(v) for c, v in apr.items()}
    najbolji = max(stupci, key=lambda c: average_precision_score(y, P[c]))

    redovi = []
    for c in stupci:
        model, strat = c.split("_")
        s = P[c]
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        d_auc = auc[c] - auc[najbolji]
        d_ap = apr[c] - apr[najbolji]
        red = {
            "model": NAZIVI[model], "strategija": STRAT[strat],
            "ROC_AUC": roc_auc_score(y, s),
            "ROC_AUC_ip_donja": np.percentile(auc[c], 2.5), "ROC_AUC_ip_gornja": np.percentile(auc[c], 97.5),
            "AP": average_precision_score(y, s),
            "AP_ip_donja": np.percentile(apr[c], 2.5), "AP_ip_gornja": np.percentile(apr[c], 97.5),
            "razlika_AUC_prema_najboljem": d_auc.mean() if c != najbolji else 0.0,
            "razlika_AUC_ip_donja": np.percentile(d_auc, 2.5), "razlika_AUC_ip_gornja": np.percentile(d_auc, 97.5),
            "razlika_AP_prema_najboljem": d_ap.mean() if c != najbolji else 0.0,
            "razlika_AP_ip_donja": np.percentile(d_ap, 2.5), "razlika_AP_ip_gornja": np.percentile(d_ap, 97.5),
            "odziv_pri_FPR_0.0001": np.interp(0.0001, fpr, tpr),
            "odziv_pri_FPR_0.001": np.interp(0.001, fpr, tpr),
            "odziv_pri_FPR_0.01": np.interp(0.01, fpr, tpr),
            "max_preciznost_uz_odziv_0.8": prec[rec >= 0.8].max(),
            "broj_razlicitih_procjena": len(np.unique(s)),
        }
        # 5. Troškovi
        for omjer in (10, 50, 100):
            for naziv, prag in (("prag0.5", 0.5), ("prag_t*", 1 / (1 + omjer))):
                yh = s >= prag
                fp = int(np.sum(yh & (y == 0)))
                fn = int(np.sum(~yh & (y == 1)))
                red[f"trosak_{omjer}_{naziv}"] = fp + omjer * fn
        redovi.append(red)

    out = pd.DataFrame(redovi)
    args.izlaz.mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(args.izlaz / "dodatna_analiza.csv", index=False, encoding="utf-8-sig")
    print(f"Najbolji model prema AP: {najbolji}")
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
