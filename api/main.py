from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import logging
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_PATH = os.getenv("MODEL_PATH", "../plant_disease_model.keras")
CLASS_NAMES = ["Potato___Early_blight", "Potato___healthy", "Potato___Late_blight"]
MODEL = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global MODEL
    logger.info(f"Loading model from: {MODEL_PATH}")
    start_time = datetime.now()
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    MODEL = tf.keras.models.load_model(MODEL_PATH)
    load_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"✓ Model loaded in {load_time:.2f} seconds")
    
    yield
    
    logger.info("Shutting down...")

# Initialize FastAPI with lifespan
app = FastAPI(title="Plant Disease Detection API", lifespan=lifespan)

# CORS middleware - FIXED TYPO
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],  # ← FIXED: was "alow_methods"
    allow_headers=["*"],
)

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Image preprocessing pipeline"""
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != 'RGB' :
        logger.info(f"Converting image from {image.mode} to RGB")
        image = image.convert('RGB')
    image = image.resize((256, 256))
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Main prediction endpoint"""
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(400, "File must be an image")
        
        logger.info(f"Processing file: {file.filename}")
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        
        start_time = datetime.now()
        predictions = MODEL.predict(processed_image)
        inference_time = (datetime.now() - start_time).total_seconds()
        
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        logger.info(f"✓ Prediction: {predicted_class} ({confidence:.2%}) in {inference_time:.3f}s")
        
        return {
            "success": True,
            "prediction": predicted_class,
            "confidence": confidence,
            "all_predictions": {
                CLASS_NAMES[i]: float(predictions[0][i]) 
                for i in range(len(CLASS_NAMES))
            },
            "inference_time_seconds": inference_time
        }
        
    except Exception as e:
        logger.error(f"✗ Prediction error: {str(e)}")
        raise HTTPException(500, f"Prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Model metadata endpoint"""
    return {
        "model_type": "TensorFlow Keras CNN",
        "classes": CLASS_NAMES,
        "input_shape": [256, 256, 3],
        "model_loaded": MODEL is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
