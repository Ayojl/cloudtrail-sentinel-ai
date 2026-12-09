# Notes Orales de Soutenance — PROJET 13 : CloudTrail Sentinel

## Déroulement conseillé (10–12 minutes)
1. **Slide 1–2 (Contexte & Architecture)** : Rappeler l'objectif centré sur AWS CloudTrail IAM, la validation stricte Pydantic, l'agrégation pandas par fenêtre de 15 minutes et la comparaison Règles vs Isolation Forest vs Random Forest.
2. **Slide 3–4 (Données & Variables comportementales)** : Insister sur l'absence totale de fuite de labels (JSON purs, labels CSV séparés) et expliquer les 16 variables comportementales.
3. **Slide 5–7 (Résultats S8 hors-échantillon)** :
   - **Baseline** : Précision `1.000`, Recall `0.600`, FPR `0.000` — rapide sur signatures connues (`0s` sur SC3), aveugle à la reconnaissance SC2 (`1050s`) et à `PassRole`.
   - **Isolation Forest** : Recall `0.867` sans aucun label d'attaque (`100%` sur SC2 dès `585s`), mais FPR `0.050` concentré sur l'admin légitime `alice.martin` (`40%`).
   - **Random Forest** : F1 `0.966`, mais son unique faux négatif (`EV-SC3-04`, action interne de jour avec MFA) démontre concrètement le risque de sur-apprentissage du contexte simulé !
4. **Slide 8 + Démo Live Streamlit (`streamlit run dashboard/app.py`)** :
   - Cliquer sur **1️⃣ Importer Activité Normale** (`95` événements → `0` fausse alerte).
   - Cliquer sur **2️⃣ + Injecter Escalade Privilèges (SC1)** → montrer `bob.dupont` en critique, la chronologie, les 3 scores et les indices d'investigation.
