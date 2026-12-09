# Guide de Passation Binôme — PROJET 13 : CloudTrail Sentinel

Ce document permet à ton binôme de récupérer, lancer, tester et enrichir le projet en **moins de 3 minutes**.

---

## 1. Cloner & Lancer sur Windows (PowerShell ou CMD)

```powershell
git clone https://github.com/Ayojl/cloudtrail-sentinel.git
cd cloudtrail-sentinel

python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# Lancer l'interface Streamlit de soutenance :
.\.venv\Scripts\streamlit run dashboard\app.py
```
- Le dashboard s'ouvre automatiquement sur **`http://localhost:8501`**.
- **Astuce importante :** Le dashboard fonctionne **même si FastAPI n'est pas lancé** (mode autonome intégré). Si vous voulez montrer l'architecture complète **Streamlit + FastAPI** au jury, ouvrez simplement un 2e terminal :
  ```powershell
  .\.venv\Scripts\uvicorn api.main:app --reload --port 8000
  ```
  Streamlit détectera automatiquement FastAPI et affichera un badge vert **`API FastAPI connectée`**.

---

## 2. Organisation du Code (Où travailler ?)

- `sentinel/schemas.py` & `sentinel/validator.py` : Validation **Pydantic v2** des journaux AWS CloudTrail JSON/JSONL.
- `sentinel/scenarios.py` : Générateur déterministe du corpus annoté (**S1 & S2** : `train_corpus.json` + `eval_corpus.json` + `data/soutenance/`).
- `sentinel/baseline_rules.py` : **S3** — Baseline de 7 règles heuristiques IAM (`R01` à `R07`).
- `sentinel/features.py` : **S4** — Agrégation comportementale **`pandas`** par `(identité, fenêtre 15 min)` → 16 features.
- `sentinel/ml_models.py` : **S5** — Entraînement, calibration et explication locale d'**`IsolationForest`** et **`RandomForestClassifier`** (**`scikit-learn`**).
- `api/main.py` : **S6** — API REST **`FastAPI`** (`/api/validate`, `/api/analyze`, `/api/session/*`, `/api/evaluation`).
- `dashboard/app.py` : **S7 & S9** — Chronologie et console interactive **`Streamlit`**.
- `sentinel/evaluation.py` : **S8** — Calcul hors-échantillon du **Recall par scénario**, des **Faux positifs par identité** et du **Délai de détection `Δt`**.
- `report/PROJET13_CloudTrail_Sentinel_Rapport.pdf` : Rapport technique complet avec les graphiques réels.
- `presentation/PROJET13_CloudTrail_Sentinel_Soutenance.pptx` + `NOTES_ORALES.md` : Slides PowerPoint de soutenance + notes d'oral.

---

## 3. Commandes Utiles pour Continuer le Travail

```powershell
# Lancer les 20 tests automatisés (94% de couverture)
.\.venv\Scripts\pytest -v --cov=sentinel --cov=api

# Régénérer le corpus, ré-entraîner Isolation Forest + Random Forest et recalculer les métriques S8
.\.venv\Scripts\python scripts\build_all.py

# Régénérer les 4 graphiques PNG + le rapport PDF + le PowerPoint PPTX
.\.venv\Scripts\python scripts\generate_figures_and_deliverables.py
```

---

## 4. Pistes d'Amélioration si le Binôme veut Ajouter sa Touche

1. **Tester des fenêtres glissantes multi-échelles (`5 min` vs `15 min` vs `60 min`)** dans `sentinel/evaluation.py` pour tracer une courbe *Recall vs Délai de détection Δt*.
2. **Ajouter un 3e modèle ML de comparaison** (ex: `OneClassSVM` ou `LocalOutlierFactor` de `scikit-learn`) dans `sentinel/ml_models.py`.
3. **Enrichir les scénarios (`sentinel/scenarios.py`)** avec un abus de fédération SSO (`AssumeRoleWithSAML`) ou d'instance EC2 (`ec2:RunInstances` avec profil IAM privilégié).
