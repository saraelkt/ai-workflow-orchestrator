"""
Tests unitaires pour les agents AIWO
Usage: pytest tests/test_agents.py -v
"""

import pytest
import sys
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import TypedDict, Dict, Any, List, Optional


class OrchestratorState(TypedDict):
    dataset_uri: str
    data_schema: Dict[str, str]
    cleaned_uri: Optional[str]
    cleaning_summary: Dict[str, Any]
    artefacts: List[str]
    flags: Dict[str, bool]
    normalize_columns: List[str]
    llm_call: Any
    report_html: str | None
    report_pdf: str | None
    kpi_dashboard_path: Optional[str]


@pytest.fixture
def sample_state():
    """Fixture pour créer un état de test"""
    return {
        "dataset_uri": "data/raw/HR_large_dataset.csv",
        "data_schema": {},
        "cleaned_uri": None,
        "cleaning_summary": {},
        "artefacts": [],
        "flags": {},
        "normalize_columns": [],
        "llm_call": None,
        "report_html": None,
        "report_pdf": None,
        "kpi_dashboard_path": None,
    }


@pytest.fixture
def dataset_with_data():
    """Créer un mini dataset de test"""
    import pandas as pd
    import numpy as np
    
    np.random.seed(42)
    n = 100
    
    df = pd.DataFrame({
        "employee_id": range(1, n+1),
        "age": np.random.randint(21, 60, n),
        "performance_score": np.random.uniform(1, 5, n),
        "monthly_salary": np.random.randint(2000, 5000, n),
        "satisfaction": np.random.uniform(0, 1, n)
    })
    
    test_file = Path("data/raw/test_dataset.csv")
    test_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(test_file, index=False)
    
    yield str(test_file)
    
    # Cleanup
    if test_file.exists():
        test_file.unlink()


class TestAgentIngest:
    """Tests pour l'agent d'ingestion"""
    
    def test_ingest_creates_parquet(self, sample_state, dataset_with_data):
        """Test que l'ingest crée bien un fichier parquet"""
        from AIWO_A import agent_ingest
        
        sample_state["dataset_uri"] = dataset_with_data
        result = agent_ingest(sample_state)
        
        assert result["cleaned_uri"] is not None
        assert Path(result["cleaned_uri"]).exists()
        assert result["cleaned_uri"].endswith(".parquet")
        assert result["data_schema"] != {}
    
    def test_ingest_schema_detection(self, sample_state, dataset_with_data):
        """Test que le schéma est correctement détecté"""
        from AIWO_A import agent_ingest
        
        sample_state["dataset_uri"] = dataset_with_data
        result = agent_ingest(sample_state)
        
        schema = result["data_schema"]
        assert "age" in schema
        assert "performance_score" in schema
        assert len(schema) > 0


class TestAgentClean:
    """Tests pour l'agent de nettoyage"""
    
    def test_clean_reduces_na(self, sample_state, dataset_with_data):
        """Test que le nettoyage réduit les NA"""
        from AIWO_A import agent_ingest, agent_clean
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        result = agent_clean(sample_state)
        
        assert result["flags"]["clean_done"] is True
        assert result["cleaning_summary"]["na_after"] <= result["cleaning_summary"]["na_before"]
    
    def test_clean_output_exists(self, sample_state, dataset_with_data):
        """Test que le fichier nettoyé est créé"""
        from AIWO_A import agent_ingest, agent_clean
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        result = agent_clean(sample_state)
        
        assert result["cleaned_uri"] is not None
        assert Path(result["cleaned_uri"]).exists()


class TestAgentAnalyze:
    """Tests pour l'agent d'analyse"""
    
    def test_analyze_generates_profiling(self, sample_state, dataset_with_data):
        """Test que l'analyse génère du profiling"""
        from AIWO_A import agent_ingest, agent_clean, agent_analyze
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        result = agent_analyze(sample_state)
        
        assert "profiling" in result["cleaning_summary"]
        assert result["flags"]["analyze_done"] is True
    
    def test_analyze_detects_anomalies(self, sample_state, dataset_with_data):
        """Test que l'analyse détecte les anomalies"""
        from AIWO_A import agent_ingest, agent_clean, agent_analyze
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        result = agent_analyze(sample_state)
        
        assert "anomalies" in result["cleaning_summary"]
        assert "anomaly_count" in result["cleaning_summary"]["anomalies"]


class TestAgentModel:
    """Tests pour l'agent de modélisation"""
    
    def test_model_training(self, sample_state, dataset_with_data):
        """Test que le modèle s'entraîne correctement"""
        from AIWO_A import agent_ingest, agent_clean, agent_analyze, agent_model
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        
        # Forcer le passage du gate
        sample_state["flags"]["human_gate"] = False
        
        result = agent_model(sample_state)
        
        assert "model" in result["cleaning_summary"]
        assert result["flags"]["model_done"] is True
    
    def test_model_metrics_exist(self, sample_state, dataset_with_data):
        """Test que les métriques du modèle sont présentes"""
        from AIWO_A import agent_ingest, agent_clean, agent_analyze, agent_model
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        sample_state["flags"]["human_gate"] = False
        
        result = agent_model(sample_state)
        
        model_info = result["cleaning_summary"]["model"]
        assert "r2_score" in model_info
        assert "rmse" in model_info
        assert "target" in model_info


class TestAgentAutoML:
    """Tests pour l'agent AutoML"""
    
    def test_automl_improves_score(self, sample_state, dataset_with_data):
        """Test que l'AutoML teste plusieurs modèles"""
        from AIWO_A import (agent_ingest, agent_clean, agent_analyze, 
                            agent_model, agent_automl)
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        sample_state["flags"]["human_gate"] = False
        sample_state = agent_model(sample_state)
        
        result = agent_automl(sample_state)
        
        assert "automl" in result["cleaning_summary"]
        assert "best_model_name" in result["cleaning_summary"]["automl"]
        assert "best_score" in result["cleaning_summary"]["automl"]


class TestAgentRecommendations:
    """Tests pour l'agent de recommandations"""
    
    def test_recommendations_generated(self, sample_state, dataset_with_data):
        """Test que des recommandations sont générées"""
        from AIWO_A import (agent_ingest, agent_clean, agent_analyze, 
                            agent_model, agent_recommendations)
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        sample_state["flags"]["human_gate"] = False
        sample_state = agent_model(sample_state)
        
        result = agent_recommendations(sample_state)
        
        assert "recommendations" in result["cleaning_summary"]
        assert isinstance(result["cleaning_summary"]["recommendations"], list)


class TestAgentMonitoring:
    """Tests pour l'agent de monitoring"""
    
    def test_monitoring_creates_alerts(self, sample_state, dataset_with_data):
        """Test que le monitoring génère des alertes si nécessaire"""
        from AIWO_A import (agent_ingest, agent_clean, agent_analyze, 
                            agent_monitoring)
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        
        result = agent_monitoring(sample_state)
        
        assert "alerts" in result
        assert isinstance(result["alerts"], list)
        assert result["flags"]["monitoring_done"] is True


class TestAgentVersioning:
    """Tests pour l'agent de versioning"""
    
    def test_versioning_creates_metadata(self, sample_state, dataset_with_data):
        """Test que le versioning crée des métadonnées"""
        from AIWO_A import (agent_ingest, agent_clean, agent_analyze, 
                            agent_model, agent_model_versioning)
        
        sample_state["dataset_uri"] = dataset_with_data
        sample_state = agent_ingest(sample_state)
        sample_state = agent_clean(sample_state)
        sample_state = agent_analyze(sample_state)
        sample_state["flags"]["human_gate"] = False
        sample_state = agent_model(sample_state)
        
        result = agent_model_versioning(sample_state)
        
        assert "model_version" in result
        assert result["flags"]["versioning_done"] is True
        assert Path("artefacts/versions").exists()


class TestWorkflow:
    """Tests d'intégration du workflow complet"""
    
    def test_full_workflow(self, sample_state, dataset_with_data):
        """Test du workflow complet"""
        from AIWO_A import app
        
        sample_state["dataset_uri"] = dataset_with_data
        
        # Mock du LLM
        def mock_llm(prompt):
            return '{"resume": "Test", "analyse_dataset": "Test", "analyse_modele": "Test", "analyse_anomalies": "Test", "recommandations": "Test", "plot_insights": []}'
        
        sample_state["llm_call"] = mock_llm
        
        # Exécuter le workflow
        final_state = app.invoke(sample_state)
        
        assert final_state is not None
        assert len(final_state["artefacts"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
