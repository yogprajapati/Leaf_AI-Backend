import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from model_loader import get_all_models, get_model
from preprocessor import ImagePreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ===== STARTUP EVENT =====
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all TFLite models on startup."""
    logger.info("🚀 Starting up: Loading all TFLite models...")
    try:
        models = get_all_models()
        logger.info(f"✅ Successfully loaded {len(models)} models on startup")
        for name in models.keys():
            logger.info(f"   - {name}: ready")
    except Exception as e:
        logger.error(f"❌ Failed to load models on startup: {e}")
    
    yield
    
    logger.info("🛑 Shutting down...")

# ===== FastAPI Setup =====
app = FastAPI(
    title="Potato Disease API (TFLite)",
    description="API for classifying potato leaf diseases using TFLite models",
    version="2.0.0",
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

logger.info(f"Using class label order: {CLASS_LABELS}")

# Response model
class PredictionResponse(BaseModel):
    model: str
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
        "message": "Potato Disease Classification API (TFLite)",
        "available_models": ["vgg16", "resnet50", "custom_cnn"],
        "classes": CLASS_LABELS,
    }

# ===== PREDICTION ENDPOINTS =====
def run_tflite_inference(interpreter, processed_image: np.ndarray, model_name: str) -> np.ndarray:
    """
    Run inference using TFLite interpreter with batch size handling.
    
    Args:
        interpreter: TFLite Interpreter instance
        processed_image: Preprocessed image array (1, 256, 256, 3) as float32
        model_name: Name of model to handle batch size differences
    
    Returns:
        Prediction output array
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Get expected input shape from model
    expected_shape = input_details[0]['shape']
    expected_batch_size = expected_shape[0]
    
    logger.info(f"[{model_name}] Expected batch size: {expected_batch_size}, input shape: {processed_image.shape}")
    
    # If batch size doesn't match, reshape/pad input
    if processed_image.shape[0] != expected_batch_size:
        if model_name == "custom_cnn" and expected_batch_size == 32:
            # Pad batch to 32 if custom CNN expects it
            padded_image = np.zeros((expected_batch_size, 256, 256, 3), dtype=np.float32)
            padded_image[0] = processed_image[0]
            processed_image = padded_image
            logger.info(f"[{model_name}] Padded batch from 1 to {expected_batch_size}")
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], processed_image)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Extract only the first prediction (our actual sample)
    if output.shape[0] != 1:
        output = output[0:1]
    
    return output

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = "vgg16"):
    """
    Predict potato disease from an image using a single model.
    
    Args:
        file: Image file (JPG, PNG, etc.)
        model_name: Model to use (vgg16, resnet50, custom_cnn)
    
    Returns:
        PredictionResponse with class name and confidence
    """
    
    # Validate model name
    if model_name not in ["vgg16", "resnet50", "custom_cnn"]:
        raise HTTPException(status_code=400, detail="Invalid model name")
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image data
        image_data = await file.read()
        
        # Preprocess image
        processed_image = ImagePreprocessor.preprocess(image_data, model_name)
        
        # Get TFLite interpreter
        interpreter = get_model(model_name)
        
        # Run inference
        predictions = run_tflite_inference(interpreter, processed_image, model_name)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Build response
        all_predictions = {
            CLASS_LABELS[i]: float(predictions[0][i]) for i in range(len(CLASS_LABELS))
        }
        
        logger.info(f"Prediction with {model_name}: {CLASS_LABELS[predicted_class_idx]} ({confidence:.2%})")
        
        return PredictionResponse(
            model=model_name,
            class_name=CLASS_LABELS[predicted_class_idx],
            confidence=confidence,
            all_predictions=all_predictions,
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict-ensemble")
async def predict_ensemble(file: UploadFile = File(...)):
    """
    Get predictions from all three TFLite models and return average confidence.
    Matches frontend interface expected by PredictionResults component.
    """
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        image_data = await file.read()
        
        model_names = ["vgg16", "resnet50", "custom_cnn"]
        confidence_scores = {label: [] for label in CLASS_LABELS}
        predictions_list = []

        # Loop through models
        for model_name in model_names:
            processed_image = ImagePreprocessor.preprocess(image_data, model_name)
            interpreter = get_model(model_name)
            preds = run_tflite_inference(interpreter, processed_image, model_name)

            # Find top prediction
            predicted_class_idx = int(np.argmax(preds[0]))
            class_name = CLASS_LABELS[predicted_class_idx]
            confidence = float(preds[0][predicted_class_idx])

            # Collect all predictions
            all_predictions = {
                CLASS_LABELS[i]: float(preds[0][i]) for i in range(len(CLASS_LABELS))
            }

            logger.info(f"[{model_name}] Predictions: {all_predictions}")

            predictions_list.append({
                "model": model_name,
                "prediction": class_name,
                "confidence": confidence,
                "class_name": class_name,
                "all_predictions": all_predictions
            })

            # For ensemble averaging
            for i, label in enumerate(CLASS_LABELS):
                confidence_scores[label].append(preds[0][i])
        
        # Average confidence for ensemble
        avg_predictions = {
            label: float(np.mean(confidence_scores[label])) for label in CLASS_LABELS
        }

        final_class_idx = int(np.argmax([avg_predictions[label] for label in CLASS_LABELS]))
        final_class = CLASS_LABELS[final_class_idx]
        final_confidence = avg_predictions[final_class]

        logger.info(f"Ensemble prediction: {final_class} ({final_confidence:.2%})")

        return {
            "ensemble_prediction": final_class,
            "ensemble_confidence": final_confidence,
            "predictions": predictions_list
        }

    except Exception as e:
        logger.error(f"Ensemble prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ensemble prediction failed: {str(e)}")
