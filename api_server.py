"""
API FastAPI pour servir le modèle AIWO en production
Usage: uvicorn api_server:app --reload
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from typing import List, Dict
from pathlib import Path
import json

app = FastAPI(
    title="AIWO Prediction API",
    description="API pour prédictions ML via AI Workflow Orchestrator",
    version="1.0.0"
)

# Variables globales
MODEL = None
MODEL_VERSION = None
FEATURE_COLS = []

# Charger le modèle au démarrage
@app.on_event("startup")
async def load_model():
    global MODEL, MODEL_VERSION, FEATURE_COLS
    
    try:
        # Chercher le dernier modèle versionné
        versions_dir = Path("artefacts/versions")
        if versions_dir.exists():
            version_files = list(versions_dir.glob("model_v*.json"))
            if version_files:
                # Prendre la version la plus récente
                latest_version = max(version_files, key=lambda p: p.stat().st_mtime)
                
                with open(latest_version, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                MODEL_VERSION = metadata['version_id']
                FEATURE_COLS = metadata['dataset']['features']
                
                # Charger le modèle
                model_file = versions_dir / f"model_v{MODEL_VERSION}.pkl"
                if model_file.exists():
                    MODEL = joblib.load(model_file)
                    print(f"✅ Modèle v{MODEL_VERSION} chargé")
                    print(f"   Features: {FEATURE_COLS}")
                    return
        
        # Fallback: charger le modèle AutoML
        model_path = Path("artefacts/best_model_automl.pkl")
        if model_path.exists():
            MODEL = joblib.load(model_path)
            MODEL_VERSION = "latest"
            print(f"✅ Modèle AutoML chargé")
        else:
            print("⚠️ Aucun modèle trouvé")
    
    except Exception as e:
        print(f"❌ Erreur chargement modèle: {e}")


class PredictionRequest(BaseModel):
    features: Dict[str, float]
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "age": 35,
                    "department": "Production",
                    "performance_score": 3.5,
                    "monthly_salary": 2500,
                    "overtime_hours": 5,
                    "absenteeism": 1,
                    "stress_level": 0.4
                }
            }
        }


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str
    confidence: float = 0.85  # Simplifié
    features_used: List[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str = None
    features_count: int = 0


@app.get("/", response_model=Dict[str, str])
async def root():
    """Endpoint racine"""
    return {
        "message": "AIWO Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "model_info": "/model/info"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Vérifier l'état de l'API"""
    return HealthResponse(
        status="healthy" if MODEL is not None else "no_model",
        model_loaded=MODEL is not None,
        model_version=MODEL_VERSION,
        features_count=len(FEATURE_COLS)
    )


@app.get("/model/info")
async def model_info():
    """Informations sur le modèle chargé"""
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Aucun modèle chargé")
    
    return {
        "version": MODEL_VERSION,
        "type": type(MODEL).__name__,
        "features": FEATURE_COLS,
        "features_count": len(FEATURE_COLS)
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Faire une prédiction avec le modèle
    """
    if MODEL is None:
        raise HTTPException(
            status_code=503, 
            detail="Modèle non disponible - vérifier /health"
        )
    
    try:
        # Vérifier que toutes les features sont présentes
        missing_features = set(FEATURE_COLS) - set(request.features.keys())
        if missing_features:
            raise HTTPException(
                status_code=400,
                detail=f"Features manquantes: {list(missing_features)}"
            )
        
        # Convertir en DataFrame
        input_df = pd.DataFrame([request.features])
        
        # S'assurer que les colonnes sont dans le bon ordre
        input_df = input_df[FEATURE_COLS]
        
        # Faire la prédiction
        prediction = MODEL.predict(input_df)[0]
        
        # Estimer la confiance (simplifié - à améliorer)
        confidence = 0.85
        
        return PredictionResponse(
            prediction=float(prediction),
            model_version=MODEL_VERSION,
            confidence=confidence,
            features_used=FEATURE_COLS
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur prédiction: {str(e)}")


@app.post("/batch_predict")
async def batch_predict(requests: List[PredictionRequest]):
    """
    Prédictions par lot
    """
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible")
    
    try:
        results = []
        for req in requests:
            input_df = pd.DataFrame([req.features])
            input_df = input_df[FEATURE_COLS]
            prediction = MODEL.predict(input_df)[0]
            
            results.append({
                "prediction": float(prediction),
                "model_version": MODEL_VERSION
            })
        
        return {
            "count": len(results),
            "predictions": results
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("🚀 Démarrage du serveur AIWO API...")
    print("📍 URL: http://localhost:8000")
    print("📚 Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
