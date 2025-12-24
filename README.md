# AI Workflow Orchestrator (AIWO)

Un système avancé d'orchestration de workflows ML avec agents intelligents, AutoML, explainability et monitoring.

## 🚀 Fonctionnalités

### Core Features

- **Ingestion de données** - Chargement et validation automatiques
- **Nettoyage intelligent** - Prétraitement adaptatif
- **Analyse profonde** - Profiling, tendances, corrélations
- **Modélisation** - Détection automatique de cible et features
- **Détection d'anomalies** - Isolation Forest
- **Visualisations** - Graphiques interactifs Plotly
- **Rapport PDF** - Documentation complète avec reportlab
- **Dashboard KPI** - Métriques temps réel

### 🆕 Nouvelles Fonctionnalités

- **AutoML** - Test automatique de plusieurs modèles (RandomForest, GradientBoosting)
- **Explainability** - Interprétation SHAP des prédictions
- **Recommandations** - Suggestions automatiques basées sur l'analyse
- **Monitoring & Alertes** - Détection de dérives et alertes temps réel
- **Model Versioning** - Gestion des versions avec métadonnées
- **API FastAPI** - Serveur de prédiction REST
- **Tests automatisés** - Suite de tests pytest

## 📦 Installation

```bash
# Cloner le repository
git clone https://github.com/votre-repo/ai-workflow-orchestrator.git
cd ai-workflow-orchestrator

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

## 📋 Requirements

```txt
polars>=0.19.0
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
plotly>=5.17.0
kaleido>=0.2.1
pyarrow>=13.0.0
langgraph>=0.0.20
reportlab>=4.0.0
fastapi>=0.104.0
uvicorn>=0.24.0
pydantic>=2.4.0
shap>=0.43.0
pytest>=7.4.0
pytest-cov>=4.1.0
```

## 🎯 Usage

### Option 1: Notebook Jupyter

```bash
jupyter notebook AIWO_A.ipynb
```

Exécuter toutes les cellules pour lancer le workflow complet.

### Option 2: Script Python

```python
from AIWO_A import app, OrchestratorState, llm_call

initial_state = {
    "dataset_uri": "data/raw/HR_large_dataset.csv",
    "data_schema": {},
    "cleaned_uri": None,
    "cleaning_summary": {},
    "artefacts": [],
    "flags": {},
    "normalize_columns": [],
    "llm_call": llm_call,
    "report_html": None,
    "report_pdf": None,
    "kpi_dashboard_path": None,
}

final_state = app.invoke(initial_state)
print(f"Pipeline terminé - {len(final_state['artefacts'])} artefacts générés")
```

### Option 3: API FastAPI

```bash
# Démarrer le serveur
uvicorn api_server:app --reload

# Ou directement
python api_server.py
```

**Endpoints disponibles:**

- `GET /` - Informations API
- `GET /health` - Status du serveur
- `GET /model/info` - Infos sur le modèle chargé
- `POST /predict` - Prédiction simple
- `POST /batch_predict` - Prédictions par lot

**Documentation interactive:** http://localhost:8000/docs

**Exemple de requête:**

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "age": 35,
      "performance_score": 3.5,
      "monthly_salary": 2500,
      "overtime_hours": 5,
      "absenteeism": 1,
      "stress_level": 0.4
    }
  }'
```

## 🧪 Tests

```bash
# Exécuter tous les tests
pytest tests/test_agents.py -v

# Avec couverture de code
pytest tests/test_agents.py -v --cov=. --cov-report=html

# Ouvrir le rapport de couverture
open htmlcov/index.html  # macOS
start htmlcov/index.html  # Windows
```

## 📊 Architecture

```mermaid
graph TD
    A[START] --> B[Ingest]
    B --> C[Clean]
    C --> D[Analyze]
    D --> E{Gate?}
    E -->|Pass| F[Model]
    E -->|Fail| M[Report]
    F --> G[AutoML]
    G --> H[Explainability]
    H --> I[Recommendations]
    I --> J[Monitoring]
    J --> K[Versioning]
    K --> L[Dashboard]
    L --> M[Report]
    M --> N[END]
```

## 📁 Structure du Projet

```
ai-workflow-orchestrator/
├── AIWO_A.ipynb           # Notebook principal
├── api_server.py          # API FastAPI
├── README.md              # Documentation
├── requirements.txt       # Dépendances
├── data/
│   ├── raw/              # Données brutes
│   └── processed/        # Données nettoyées
├── artefacts/
│   ├── versions/         # Modèles versionnés
│   ├── *.html            # Visualisations
│   ├── *.png             # Graphiques
│   ├── *.pkl             # Modèles
│   ├── alerts.json       # Alertes
│   └── *_rapport.pdf     # Rapports
└── tests/
    └── test_agents.py    # Tests unitaires
```

## 🔧 Configuration

### Variables d'environnement

Créer un fichier `.env`:

```env
# LLM Configuration
OPENAI_API_KEY=your_api_key_here
ANTHROPIC_API_KEY=your_api_key_here

# Model Settings
DEFAULT_MODEL=gpt-4
TEMPERATURE=0.7

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
```

### Personnalisation du Workflow

```python
# Modifier le state initial
initial_state = {
    "dataset_uri": "votre_dataset.csv",
    "normalize_columns": ["colonne1", "colonne2"],  # Colonnes à normaliser
    # ... autres paramètres
}

# Ajouter des agents personnalisés
def agent_custom(state):
    # Votre logique
    return state

workflow.add_node("custom", agent_custom)
workflow.add_edge("analyze", "custom")
```

## 📈 Métriques & KPIs

Le dashboard affiche:

- **R² Score** - Performance du modèle
- **Complétude** - % de données valides
- **Anomalies** - Nombre et ratio
- **Gate Status** - Validation qualité
- **Performance comparée** - Train vs CV

## 🔍 Explainability

SHAP (SHapley Additive exPlanations) permet de comprendre:

- Importance des features
- Impact de chaque variable sur les prédictions
- Interactions entre features
- Décisions individuelles du modèle

## 🎨 Visualisations

Générées automatiquement:

1. **Distributions** - Histogrammes des variables numériques
2. **Catégories** - Bar charts des variables catégorielles
3. **Corrélations** - Heatmap des corrélations
4. **Anomalies** - Timeline avec détection
5. **Prédictions** - Scatter plot réel vs prédit
6. **SHAP** - Summary plot et feature importance

## 🚨 Monitoring & Alertes

Système d'alertes automatique:

- **CRITICAL** - Intervention immédiate requise
- **WARNING** - Surveillance accrue recommandée
- **INFO** - Informations générales

Déclencheurs:

- Anomalies > 10% (CRITICAL)
- R² CV < 0.5 (CRITICAL)
- Valeurs manquantes > 10% (WARNING)
- Gate échoué (CRITICAL)

## 📦 Model Versioning

Chaque modèle entraîné est versionné avec:

- **ID unique** - Hash des paramètres
- **Métadonnées** - Dataset, features, hyperparamètres
- **Performances** - R², RMSE, scores CV
- **Qualité** - Anomalies, NA, gate status
- **Timestamp** - Date de création

## 🛣️ Roadmap

- [ ] Support multi-datasets
- [ ] Intégration MLflow
- [ ] Feature store
- [ ] A/B Testing automatique
- [ ] Drift detection avancé
- [ ] Intégration cloud (AWS/Azure/GCP)
- [ ] Interface web React
- [ ] Support deep learning
- [ ] Pipelines Airflow/Prefect

## 🤝 Contribution

Les contributions sont les bienvenues!

1. Fork le projet
2. Créer une branche (`git checkout -b feature/amelioration`)
3. Commit (`git commit -m 'Ajout fonctionnalité'`)
4. Push (`git push origin feature/amelioration`)
5. Ouvrir une Pull Request

## 📝 License

MIT License - voir le fichier [LICENSE](LICENSE)

## 👥 Auteurs

- Votre Nom - [@votre_handle](https://twitter.com/votre_handle)

## 🙏 Remerciements

- LangGraph pour l'orchestration
- Plotly pour les visualisations
- SHAP pour l'explainability
- FastAPI pour l'API
- scikit-learn pour le ML

## 📞 Support

Pour toute question:

- Email: support@votre-domaine.com
- Issues: https://github.com/votre-repo/ai-workflow-orchestrator/issues
- Discussions: https://github.com/votre-repo/ai-workflow-orchestrator/discussions
