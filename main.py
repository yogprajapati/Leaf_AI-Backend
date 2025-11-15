import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from model_loader import load_model, get_interpreter
from preprocessor import ImagePreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===== STARTUP EVENT =====
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load VGG16 model on startup."""
    logger.info("🚀 Starting up: Loading VGG16 TFLite model...")
    try:
        load_model()
        logger.info("✅ VGG16 model successfully loaded on startup")
    except Exception as e:
        logger.error(f"❌ Failed to load model on startup: {e}")
        raise
    
    yield
    
    logger.info("🛑 Shutting down...")

# ===== FastAPI Setup =====
app = FastAPI(
    title="Potato Disease API (VGG16 TFLite)",
    description="API for classifying potato leaf diseases using VGG16 TFLite model",
    version="3.0.0",
    lifespan=lifespan
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://leafai.zentor.site", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Class labels (must match class order used during model training)
CLASS_LABELS = ["Early Blight", "Healthy", "Late Blight"]

logger.info(f"Using class labels: {CLASS_LABELS}")

# Response model
class PredictionResponse(BaseModel):
    class_name: str
    confidence: float
    all_predictions: dict

# ===== HEALTH CHECK ENDPOINT =====
@app.get("/ping")
async def ping():
    """
    Lightweight health check endpoint - does NOT load models.
    Used by frontend to detect when backend is awake.
    """
    return {"status": "alive"}

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "message": "Potato Disease Classification API (VGG16 TFLite)",
        "model": "VGG16",
        "classes": CLASS_LABELS,
    }

# ===== PREDICTION ENDPOINT =====
def run_tflite_inference(interpreter, processed_image: np.ndarray) -> np.ndarray:
    """
    Run inference using TFLite interpreter.
    
    Args:
        interpreter: TFLite Interpreter instance
        processed_image: Preprocessed image array (1, 256, 256, 3) as float32
    
    Returns:
        Prediction output array
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], processed_image)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    return output

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict potato disease from an image using VGG16.
    
    Args:
        file: Image file (JPG, PNG, etc.)
    
    Returns:
        PredictionResponse with class name and confidence
    """
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await file.read()
        
        # Preprocess image
        processed_image = ImagePreprocessor.preprocess(image_data)
        
        # Get VGG16 interpreter
        interpreter = get_interpreter()
        
        # Run inference
        predictions = run_tflite_inference(interpreter, processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Build response
        all_predictions = {
            CLASS_LABELS[i]: float(predictions[0][i]) for i in range(len(CLASS_LABELS))
        }
        
        class_name = CLASS_LABELS[predicted_class_idx]
        logger.info(f"Prediction: {class_name} ({confidence:.2%})")
        
        return PredictionResponse(
            class_name=class_name,
            confidence=confidence,
            all_predictions=all_predictions,
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
