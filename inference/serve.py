from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import numpy as np
import logging
import os
from pathlib import Path
import json
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CareerSync ML Inference Service",
    description="BERT-based email classification for job application tracking",
    version="1.0.0"
)

# Global variables for model and components
classifier = None
vectorizer = None
label_encoder = None
model_config = None

class PredictionRequest(BaseModel):
    texts: List[str]

class PredictionResponse(BaseModel):
    predictions: List[Dict[str, Any]]

class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    labels: List[str]
    confidence_threshold: float

# Email classification labels
LABELS = [
    'applied',
    'under_review', 
    'interview',
    'next_round',
    'offer',
    'rejected',
    'invitation',
    'unknown'
]

def load_model():
    """Load the trained TF-IDF model and components"""
    global classifier, vectorizer, label_encoder, model_config
    
    try:
        # Get the directory where this script is located
        script_dir = Path(__file__).parent
        model_path = script_dir / "model"
        
        # Check if trained model exists
        if model_path.exists() and (model_path / "classifier.pkl").exists():
            logger.info("Loading trained TF-IDF model...")
            
            # Load vectorizer
            with open(model_path / "vectorizer.pkl", 'rb') as f:
                vectorizer = pickle.load(f)
            
            # Load classifier
            with open(model_path / "classifier.pkl", 'rb') as f:
                classifier = pickle.load(f)
            
            # Load label encoder
            with open(model_path / "label_encoder.pkl", 'rb') as f:
                label_encoder = pickle.load(f)
            
            # Load metadata
            metadata_path = model_path / "model_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    model_config = json.load(f)
            
            logger.info(f"Model loaded successfully. Classes: {label_encoder.classes_.tolist()}")
            
        else:
            raise FileNotFoundError(f"Model files not found in {model_path}")
            
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        # Create fallback label encoder
        label_encoder = LabelEncoder()
        label_encoder.fit(LABELS)
        model_config = {"model_type": "fallback", "classes": LABELS}
        
        logger.warning("Using fallback mode - trained model not available")
        
        logger.info(f"Model loaded successfully. Labels: {LABELS}")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise e

def preprocess_text(text: str) -> str:
    """Preprocess email text for classification"""
    if not text:
        return ""
    
    # Basic text cleaning
    text = text.strip()
    
    # Limit text length to avoid token limit issues
    max_chars = 2000
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    
    return text

def predict_single(text: str) -> Dict[str, Any]:
    """Make prediction for a single text"""
    try:
        # Preprocess text
        processed_text = preprocess_text(text)
        
        if not processed_text:
            return {
                "label": "unknown",
                "confidence": 0.1,
                "probabilities": {label: 0.0 for label in LABELS}
            }
        
        # Vectorize text
        if vectorizer is None or classifier is None:
            return {
                "label": "unknown",
                "confidence": 0.1,
                "probabilities": {label: 0.0 for label in LABELS}
            }
        
        text_vector = vectorizer.transform([processed_text])
        
        # Make prediction
        prediction_proba = classifier.predict_proba(text_vector)[0]
        predicted_idx = np.argmax(prediction_proba)
        predicted_label = label_encoder.inverse_transform([predicted_idx])[0]
        confidence = float(prediction_proba[predicted_idx])
        
        # Create probability distribution
        prob_dict = {}
        for i, label in enumerate(label_encoder.classes_):
            prob_dict[label] = float(prediction_proba[i])
        
        return {
            "label": predicted_label,
            "confidence": confidence,
            "probabilities": prob_dict
        }
        
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return {
            "label": "unknown",
            "confidence": 0.0,
            "probabilities": {label: 0.0 for label in LABELS},
            "error": str(e)
        }

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting ML Inference Service...")
    load_model()
    logger.info("ML Inference Service ready!")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "CareerSync ML Inference",
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check if model is loaded
        if classifier is None or vectorizer is None:
            return {"status": "unhealthy", "reason": "Model not loaded"}
        
        return {
            "status": "healthy",
            "model_loaded": True,
            "labels": LABELS
        }
    except Exception as e:
        return {"status": "unhealthy", "reason": str(e)}

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information"""
    if model_config is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return ModelInfo(
        model_name=model_config.get("model_name", "bert-base-uncased"),
        model_version=model_config.get("model_version", "1.0.0"),
        labels=model_config.get("labels", LABELS),
        confidence_threshold=model_config.get("confidence_threshold", 0.7)
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions for a batch of texts"""
    try:
        if classifier is None or vectorizer is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        if not request.texts:
            raise HTTPException(status_code=400, detail="No texts provided")
        
        if len(request.texts) > 100:
            raise HTTPException(status_code=400, detail="Too many texts (max 100)")
        
        predictions = []
        
        for text in request.texts:
            prediction = predict_single(text)
            predictions.append(prediction)
        
        return PredictionResponse(predictions=predictions)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/single")
async def predict_single_endpoint(text: str):
    """Make prediction for a single text (simpler endpoint)"""
    try:
        if classifier is None or vectorizer is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        if not text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        prediction = predict_single(text)
        return prediction
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in single prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/model/reload")
async def reload_model():
    """Reload the model (useful after retraining)"""
    try:
        logger.info("Reloading model...")
        load_model()
        return {"status": "success", "message": "Model reloaded successfully"}
    except Exception as e:
        logger.error(f"Error reloading model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")

@app.get("/labels")
async def get_labels():
    """Get available classification labels"""
    return {"labels": LABELS}

# Development server
if __name__ == "__main__":
    port = int(os.getenv("FASTAPI_PORT", 8001))
    uvicorn.run(
        "serve:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        log_level="info"
    )