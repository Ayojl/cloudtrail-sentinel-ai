# 🛡️ PROJET 13 — CloudTrail Sentinel

**Système hybride de détection d'anomalies comportementales et d'escalades de privilèges IAM sur journaux AWS CloudTrail JSON**  
*(Baseline Règles Heuristiques · Isolation Forest non supervisé · Random Forest supervisé)*

> **Conformité stricte au cahier des charges Projet 13 :**  
> `Python` · `pandas` · `Pydantic` · `scikit-learn` · `FastAPI` · `Streamlit` · **100 % hors-ligne (aucun compte AWS payant requis)**.

---

## 1. Vue d'ensemble (Entrée → Pipeline → Sortie)

```text
Entrée : Journaux AWS CloudTrail JSON / JSONL (schéma officiel v1.09)
   │
   ▼
[1] Validation & Normalisation (Pydantic v2 — sentinel/validator.py & schemas.py)
   • Contrôle strict des champs obligatoires, horodatages ISO-8601 UTC, déduplication eventID
   • Purge anti-fuite de toute métadonnée d'étiquetage (zéro label leakage)
   │
   ▼
[2] Agrégation Comportementale par Identité & Fenêtre de 15 min (pandas — sentinel/features.py)
   • Extraction de 16 variables numériques (volumétrie, cadence, hors-heures, IP externe,
     absence MFA, taux d'erreur, reconnaissance List*/Get*, écritures IAM, politiques Admin/*,
     modification croisée inter-identités, AssumeRole externe, sabotage CloudTrail, PassRole)
   │
   ├──► [3a] Baseline : 7 Règles Heuristiques IAM (sentinel/baseline_rules.py)
   ├──► [3b] ML Non Supervisé : Isolation Forest entraîné uniquement sur le trafic normal
   └──► [3c] ML Supervisé : Random Forest pondéré (class_weight='balanced_subsample')
   │
   ▼
Sortie (FastAPI + Dashboard Streamlit) :
   • Chronologie interactive des scores (0–100) par fenêtre et utilisateur
   • Synthèse d'anomalie par identité IAM
   • Indices d'investigation explicables (règles déclenchées + écarts σ IF + poids RF + événements liés)
```

---

## 2. Correspondance exacte avec la Feuille de Route (9 Semaines)

| Semaine | Tâche officielle (Projet 13) | Module implémenté dans le dépôt |
|---|---|---|
| **S1** | Définir 3 scénarios IAM | `sentinel/scenarios.py` (`SC1_PRIVILEGE_ESCALATION`, `SC2_RECON_PERSISTENCE`, `SC3_DEFENSE_EVASION` + trafic normal de 8 identités) |
| **S2** | Générer JSON et labels | `data/corpus/{train,eval}_corpus.json` (`2 380` événements au total) + labels séparés `*_labels.csv` + jeux de démo `data/soutenance/` |
| **S3** | Baseline règles | `sentinel/baseline_rules.py` (`R01_ADMIN_POLICY` à `R07_SUSPICIOUS_LOGIN`, scores bornés `0–100` et preuves) |
| **S4** | Extraction comportementale | `sentinel/features.py` (agrégation `pandas` par `(identity_name, window_15m)` → 16 variables + ratio d'habitude par identité) |
| **S5** | Isolation Forest / RF | `sentinel/ml_models.py` (`IsolationForest` calibré + `RandomForestClassifier` + explications locales par fenêtre) |
| **S6** | API ingestion + scoring | `api/main.py` (`FastAPI` : validation, ingestion stateless/stateful, flux de soutenance, rapport d'évaluation) |
| **S7** | Chronologie et dashboard | `dashboard/app.py` (`Streamlit` + `Plotly` : 5 onglets interactifs, fonctionne avec FastAPI ou en mode autonome direct) |
| **S8** | Tests FPR et erreurs | `sentinel/evaluation.py` + `tests/` (`20` tests Pytest passants, **94 % de couverture** du code) |
| **S9** | Démonstration Soutenance | Boutons **1️⃣ Activité Normale** → **2️⃣ Escalade de Privilèges** + `report/PROJET13_CloudTrail_Sentinel_Rapport.pdf` + `presentation/PROJET13_CloudTrail_Sentinel_Soutenance.pptx` |

---

## 3. Démarrage Rapide (Windows, macOS, Linux ou Docker)

### Option A — Exécution locale (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# (Optionnel) Régénérer le corpus, ré-entraîner les modèles et recalculer l'évaluation S8
.\.venv\Scripts\python scripts\build_all.py

# Lancer le Dashboard Streamlit (fonctionne immédiatement en mode autonome, ou connecté à FastAPI)
.\.venv\Scripts\streamlit run dashboard\app.py
```
*(Pour activer également le serveur FastAPI en parallèle dans un second terminal : `.\.venv\Scripts\uvicorn api.main:app --port 8000`)*

### Option B — Exécution locale (Linux / macOS)
```bash
make setup
make dashboard   # Ouvre http://localhost:8501 (et `make api` dans un 2e terminal pour :8000)
```

### Option C — Docker Compose (FastAPI + Streamlit)
```bash
docker compose up --build
# Streamlit : http://localhost:8501
# FastAPI   : http://localhost:8000/docs
```

---

## 4. Déroulement de la Soutenance (`Output de soutenance` — S9)

Dans le panneau latéral gauche de **Streamlit** (`http://localhost:8501`) :
1. Cliquez sur **`1️⃣ Importer Activité Normale (95 évts)`** :
   - `95` événements AWS CloudTrail valides couvrant `8` identités (`alice.martin`, `bob.dupont`, `ci-terraform-deployer`, `frank.ops`...) sont validés par Pydantic et agrégés par `pandas`.
   - **Résultat :** **`0` utilisateur en anomalie** (Baseline = `0` alerte, Random Forest = `0` alerte).
2. Cliquez ensuite sur **`2️⃣ + Injecter Escalade Privilèges (SC1)`** :
   - La séquence d'attaque sur `bob.dupont` (`AttachUserPolicy: AdministratorAccess` + politique inline wildcard `*` hors heures depuis une IP externe `185.220.101.42`) s'ajoute au flux.
   - **Résultat immédiat :** `bob.dupont` passe en **`🚨 ANOMALIE (CRITICAL)`** dans la **Chronologie** (Onglet 2), et l'**Onglet 3 (Investigation)** détaille les règles déclenchées (`R01`, `R02`), les déviations statistiques d'Isolation Forest (`+σ`) et les variables clés de la Random Forest.

---

## 5. Résultats Expérimentaux Réels Hors-Échantillon (S5 & S8)

Évaluation mesurée strictement sur `data/corpus/eval_corpus.json` (**`1 103` événements** sur 10 jours indépendants de l'entraînement → **`197` fenêtres de 15 min** : `182` normales, `15` anormales réparties sur **`12` épisodes d'attaque**, incluant des variantes furtives inédites).

### 5.1 Performances Globales Comparées

| Approche évaluée | Précision | Recall (Fenêtres) | F1-Score | FPR Global | ROC-AUC | PR-AUC | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Règles heuristiques)** | **1.000** | 0.600 | 0.750 | **0.000** | 0.800 | 0.630 | `9 / 0 / 6 / 182` |
| **Isolation Forest (Non supervisé)** | 0.591 | **0.867** | 0.703 | 0.050 | 0.963 | 0.785 | `13 / 9 / 2 / 173` |
| **Random Forest (Supervisé)** | **1.000** | **0.933** | **0.966** | **0.000** | **0.999** | **0.989** | `14 / 0 / 1 / 182` |
| **Score Hybride (Règles ∪ ML)** | **1.000** | **1.000** | **1.000** | **0.000** | **1.000** | **1.000** | `15 / 0 / 0 / 182` |

### 5.2 Comparaison du Recall par Scénario (S5)

![Recall par scénario](docs/figures/01_scenario_recall_comparison.png)

- **SC1 (Escalade de privilèges)** : La Baseline (`0.50`, `2/4` épisodes) attrape `AdministratorAccess` et `SetDefaultPolicyVersion`, mais **manque les 2 variantes inédites d'escalade indirecte `iam:PassRole + lambda:CreateFunction`** dépourvues de joker `*`. La Random Forest (`1.00`) et Isolation Forest (`0.75`) les détectent grâce aux signaux comportementaux.
- **SC2 (Reconnaissance + Persistance)** : La Baseline (`0.43` en fenêtres) est **totalement aveugle à la phase de reconnaissance `List*/Get*`** (Fenêtre 1) et manque la sonde pure `EV-SC2-04`, tandis qu'**Isolation Forest (`1.00`) et Random Forest (`1.00`) détectent 100 % des rafales dès la première fenêtre**.
- **SC3 (Sabotage CloudTrail & Backdoor externe)** : La Baseline atteint **`1.00` (`4/4` épisodes)**, alors qu'**Isolation Forest (`0.75`) et Random Forest (`0.75`) ratent toutes deux l'épisode furtif interne `EV-SC3-04`** (`1` seul appel `UpdateAssumeRolePolicy` effectué de jour avec MFA depuis une IP d'entreprise) !

### 5.3 Faux Positifs par Identité IAM (`FPR`)

![FPR par identité](docs/figures/02_fpr_by_identity.png)

- **Enseignement critique :** Sur les `9` faux positifs d'Isolation Forest (`FPR = 5.0 %`), **`6` proviennent d'`alice.martin` (`FPR = 40.0 %`)** lors de ses sprints légitimes de maintenance IAM tous les 3 jours. Un modèle non supervisé détecte la *rareté statistique*, pas l'intention malveillante.

### 5.4 Délai de Détection Moyen `Δt`

![Délai de détection](docs/figures/03_detection_latency_comparison.png)

- Sur une signature critique directe (`SC1`, `SC3`), les **règles événementielles** alertent immédiatement (`0 s` à `52.5 s`) sans attendre la clôture de la fenêtre de `15 min` (`~500–580 s`).
- Sur une attaque multi-étapes commençant par de la reconnaissance (`SC2`), **Isolation Forest et Random Forest divisent presque par deux le délai (`585 s` contre `1 050 s` soit `17,5 min` pour les règles)** en bloquant l'attaquant avant la création de clés persistantes.

---

## 6. Analyse Critique : Pourquoi les Données Simulées ne Prouvent PAS une Généralisation Cloud

Conformément aux exigences méthodologiques du **Projet 13**, même un score élevé en laboratoire synthétique **ne prouve pas** qu'un modèle généralisera sur un compte AWS de production :
1. **Volatilité réelle du bruit Cloud (`LIM-01`)** : Les environnements AWS réels exécutent des pipelines Terraform, AWS Config, AutoScaling et EKS générant des pics massifs qui feraient exploser le FPR d'`Isolation Forest` sans re-calibrage continu par rôle.
2. **Dérive conceptuelle / *Concept Drift* (`LIM-02`)** : Notre faux négatif `EV-SC3-04` sur la `Random Forest` prouve concrètement qu'un modèle supervisé sur-apprend les corrélations contextuelles de son jeu d'entraînement (IP externe + absence MFA) et échoue face à un initié agissant depuis une IP interne avec MFA.
3. **Rareté extrême des labels réels (`LIM-03`)** : En production, on ne dispose quasiment jamais d'assez de vraies compromissions IAM étiquetées pour entraîner un `Random Forest` couvrant les dizaines de vecteurs d'escalade AWS (`ssm:SendCommand`, `glue:UpdateDevEndpoint`, `sts:AssumeRoleWithSAML`, etc.).
4. **Contournement *Low-and-Slow* (`LIM-04`)** : Un attaquant espaçant ses requêtes d'un appel toutes les 20 minutes dilue ses compteurs sous le seuil de la fenêtre fixe de 15 minutes.

---

## 7. Tests Automatisés (`20` tests Pytest — `94 %` de couverture)

```bash
pytest -v --cov=sentinel --cov=api
```
Couvre la validation Pydantic, l'absence de fuite de labels, l'agrégation `pandas`, les 3 moteurs IA, les métriques S8, l'API FastAPI et le rendu headless du dashboard Streamlit (`streamlit.testing.v1.AppTest`).
