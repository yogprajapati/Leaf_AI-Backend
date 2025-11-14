# Potato Disease Classification API

FastAPI backend for classifying potato leaf diseases using three deep learning models.

## Setup

1. Place your model files in the `models/` directory:
   - `vgg16_model.keras`
   - `resnet50_model.keras`
   - `custom_cnn_model.keras`

2. Install dependencies:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

3. Run locally:
   \`\`\`bash
   uvicorn main:app --reload
   \`\`\`

## API Endpoints

### GET /
Health check and available models info.

### POST /predict
Classify a potato leaf disease image.

**Parameters:**
- `file`: Image file (required)
- `model_name`: Model to use - "vgg16", "resnet50", or "custom_cnn" (default: "vgg16")

**Response:**
\`\`\`json
{
  "model": "vgg16",
  "class_name": "Early Blight",
  "confidence": 0.95,
  "all_predictions": {
    "Early Blight": 0.95,
    "Late Blight": 0.04,
    "Healthy": 0.01
  }
}
\`\`\`

### POST /predict-ensemble
Get predictions from all three models combined.

**Response:**
\`\`\`json
{
  "ensemble_class": "Early Blight",
  "ensemble_confidence": 0.93,
  "individual_predictions": { ... },
  "averaged_predictions": { ... }
}
\`\`\`

## Deployment on Render

1. Connect your repository to Render
2. Set environment variables in Render dashboard
3. Build command: `pip install -r backend/requirements.txt`
4. Start command: `cd backend && uvicorn main:app --host 0.0.0.0 --port 8000`

## Model Requirements

All models should be:
- Saved in Keras format (.keras)
- Trained on potato leaf images
- Outputting 3 classes: Early Blight, Late Blight, Healthy
