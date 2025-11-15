import os
from pathlib import Path
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

# Ensure CPU-only mode for TFLite
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Model path - VGG16 only
MODEL_DIR = Path(__file__).parent / "models"
VGG16_MODEL_PATH = MODEL_DIR / "vgg16_model.tflite"

# Global TFLite interpreter - load once
_interpreter = None

def load_model():
    """Load the VGG16 TFLite model and create an interpreter."""
    global _interpreter
    
    if not VGG16_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {VGG16_MODEL_PATH}")
    
    try:
        logger.info(f"Loading VGG16 TFLite model from {VGG16_MODEL_PATH}")
        
        # Create TFLite interpreter
        _interpreter = tf.lite.Interpreter(model_path=str(VGG16_MODEL_PATH))
        _interpreter.allocate_tensors()
        
        logger.info("✅ VGG16 model successfully loaded and initialized")
        return _interpreter
    except Exception as e:
        logger.error(f"❌ Failed to load VGG16 model: {str(e)}")
        raise

def get_interpreter():
    """Get the global VGG16 interpreter."""
    if _interpreter is None:
        raise RuntimeError("Model not loaded. Call load_model() during startup.")
    return _interpreter
