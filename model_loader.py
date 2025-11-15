import os
from pathlib import Path
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

# Ensure CPU-only mode for TFLite
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Model paths - using TFLite format
MODEL_DIR = Path(__file__).parent / "models"

MODELS = {
    "vgg16": MODEL_DIR / "vgg16_model.tflite",
    "resnet50": MODEL_DIR / "resnet50_model.tflite",
    "custom_cnn": MODEL_DIR / "cnnmodel.tflite",
}

# Global TFLite interpreter cache
_loaded_interpreters = {}

def load_single_model(model_name: str):
    """Load a single TFLite model and create an interpreter."""
    if model_name not in MODELS:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODELS.keys())}")
    
    model_path = MODELS[model_name]
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        logger.info(f"Loading TFLite model: {model_name} from {model_path}")
        
        # Create TFLite interpreter
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        
        logger.info(f"Successfully loaded and initialized {model_name}")
        return interpreter
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {str(e)}")
        raise

def get_all_models():
    """Load all models on startup using FastAPI's lifespan event."""
    global _loaded_interpreters
    
    if not _loaded_interpreters:
        for model_name in MODELS.keys():
            try:
                _loaded_interpreters[model_name] = load_single_model(model_name)
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
                # Continue loading other models
    
    return _loaded_interpreters

def get_model(model_name: str):
    """Get a TFLite interpreter for a specific model."""
    all_interpreters = get_all_models()
    if model_name not in all_interpreters:
        raise ValueError(f"Model '{model_name}' not available")
    return all_interpreters[model_name]
