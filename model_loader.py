import os
from pathlib import Path
import tensorflow as tf
from keras.models import load_model
import logging

logger = logging.getLogger(__name__)

# Model paths - adjust these based on your directory structure
MODEL_DIR = Path(__file__).parent / "models"

MODELS = {
    "vgg16": MODEL_DIR / "vgg16_fine_tune_best_model.keras",
    "resnet50": MODEL_DIR / "resnet50_fine_tune_best_model.keras",
    "custom_cnn": MODEL_DIR / "model.h5",
}

# Global model cache
_loaded_models = {}

def load_single_model(model_name: str):
    """Load a single model from disk with error handling."""
    if model_name not in MODELS:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODELS.keys())}")
    
    model_path = MODELS[model_name]
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        logger.info(f"Loading model: {model_name} from {model_path}")
        model = load_model(str(model_path))
        logger.info(f"Successfully loaded {model_name}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {str(e)}")
        raise

def get_all_models():
    """Lazy load all models on first request."""
    global _loaded_models
    
    if not _loaded_models:
        for model_name in MODELS.keys():
            try:
                _loaded_models[model_name] = load_single_model(model_name)
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
                # Continue loading other models
    
    return _loaded_models

def get_model(model_name: str):
    """Get a specific model."""
    all_models = get_all_models()
    if model_name not in all_models:
        raise ValueError(f"Model '{model_name}' not available")
    return all_models[model_name]
