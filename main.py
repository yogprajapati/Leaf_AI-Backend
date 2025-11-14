import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np

from model_loader import get_model
from preprocessor import ImagePreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Potato Disease API",
    description="API for classifying potato leaf diseases using deep learning models",
    version="1.0.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    # Currently I m Going for Production So How to Restrict Unknown Origins
    allow_origins=["https://leafai.zentor.site"],  # Restrict in production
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

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "message": "Potato Disease Classification API",
        "available_models": ["vgg16", "resnet50", "custom_cnn"],
        "classes": CLASS_LABELS,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = "vgg16"):
    """
    Predict potato disease from an image.
    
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
        
        # Load model
        model = get_model(model_name)
        
        # Make prediction
        predictions = model.predict(processed_image)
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

# @app.post("/predict-ensemble")
# async def predict_ensemble(file: UploadFile = File(...)):
#     """
#     Get predictions from all three models and return average confidence.
#     Useful for more robust predictions.
#     """
    
#     if not file.content_type.startswith("image/"):
#         raise HTTPException(status_code=400, detail="File must be an image")
    
#     try:
#         # Read image once
#         image_data = await file.read()
        
#         model_names = ["vgg16", "resnet50", "custom_cnn"]
#         all_model_predictions = {}
#         confidence_scores = {label: [] for label in CLASS_LABELS}
        
#         # Get predictions from all models
#         for model_name in model_names:
#             processed_image = ImagePreprocessor.preprocess(image_data, model_name)
#             model = get_model(model_name)
#             predictions = model.predict(processed_image)
            
#             all_model_predictions[model_name] = {
#                 CLASS_LABELS[i]: float(predictions[0][i]) for i in range(len(CLASS_LABELS))
#             }
            
#             # Collect confidence scores for averaging
#             for i, label in enumerate(CLASS_LABELS):
#                 confidence_scores[label].append(predictions[0][i])
        
#         # Calculate average confidence for each class
#         avg_predictions = {
#             label: float(np.mean(confidence_scores[label])) for label in CLASS_LABELS
#         }
        
#         # Get final prediction
#         final_class_idx = np.argmax([avg_predictions[label] for label in CLASS_LABELS])
#         final_class = CLASS_LABELS[final_class_idx]
#         final_confidence = avg_predictions[final_class]
        
#         return {
#             "ensemble_class": final_class,
#             "ensemble_confidence": final_confidence,
#             "individual_predictions": all_model_predictions,
#             "averaged_predictions": avg_predictions,
#         }
    
#     except Exception as e:
#         logger.error(f"Ensemble prediction error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Ensemble prediction failed: {str(e)}")

@app.post("/predict-ensemble")
async def predict_ensemble(file: UploadFile = File(...)):
    """
    Get predictions from all three models and return average confidence.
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
            model = get_model(model_name)
            preds = model.predict(processed_image)

            # Find top prediction
            predicted_class_idx = int(np.argmax(preds[0]))
            class_name = CLASS_LABELS[predicted_class_idx]
            confidence = float(preds[0][predicted_class_idx])

            # Collect all predictions
            all_predictions = {
                CLASS_LABELS[i]: float(preds[0][i]) for i in range(len(CLASS_LABELS))
            }

            print(f"Predictions: {all_predictions}")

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

        # ✅ Match frontend expected structure
        return {
            "ensemble_prediction": final_class,
            "ensemble_confidence": final_confidence,
            "predictions": predictions_list
        }

    except Exception as e:
        logger.error(f"Ensemble prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ensemble prediction failed: {str(e)}")
