# Evaluacija modela strojnog učenja na neuravnoteženim podacima

Praktični dio diplomskog rada *„Evaluacija modela strojnog učenja s naglaskom na metrike točnosti, preciznosti, odziva i ROC krivulje”* (FSRE).

Uspoređuju se logistička regresija, stablo odlučivanja, slučajne šume i XGBoost na skupu Credit Card Fraud Detection (284.807 transakcija, 0,17 % prijevara). Za neuravnoteženost se koriste dvije strategije: težine klasa i SMOTE.

## Glavni rezultati (skup za testiranje, težine klasa)

| Model | ROC-AUC | AP | F1 (opt. prag) | MCC |
|---|---|---|---|---|
| Logistička regresija | 0,972 | 0,721 | 0,813 | 0,812 |
| Stablo odlučivanja | 0,913 | 0,758 | 0,817 | 0,817 |
| Slučajne šume | 0,972 | 0,854 | 0,818 | 0,818 |
| **XGBoost** | **0,980** | **0,885** | **0,870** | **0,871** |

[SLIKA]

## Struktura
- `notebook/` – Colab bilježnica
- `src/` – `evaluacija_modela.py` (učenje i evaluacija), `dodatna_analiza.py` (bootstrap usporedbe, troškovi)
- `rezultati/` – metrike, hiperparametri, dodatna analiza
- `slike/` – grafovi (300 DPI)
- `screenshots/` – snimke izvođenja u Colabu
- `data/` – upute za preuzimanje skupa podataka

## Pokretanje
1. Preuzmite `creditcard.csv` s Kagglea (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) u mapu `data/`.
2. `pip install -r requirements.txt`
3. `python src/evaluacija_modela.py --podaci data/creditcard.csv --brzo --n-boot 200`
4. `python src/dodatna_analiza.py`

Rezultati u radu dobiveni su ovim postavkama u Google Colabu (oko 98 minuta).

## Autor
[Ime i prezime], FSRE, 2026.
