from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import logging
from datetime import datetime
import uvicorn 


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Plant disease Detection API")

#CORS for the flutter app that we are actually building 
app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_credentials = True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load Keras 3 model saved as .keras
MODEL = tf.keras.models.load_model('../plant_disease_model.keras')
CLASS_NAMES = ["Early blight", "Late blight", "Healthy"]

#this is an inbuilt function
@app.on_event("startup")
async def load_model():
    global MODEL
    logger.info("Loadnig Model")
    start_time = datetime.now()
    
    MODEL= MODEL
    
    load_time = (datetime.now() - start_time).total_seconds()
    logger.info(f"Model Loaded in {load_time:.2f} seconds")
    
#now we will preprocess the loaded model
def preprocess_image(image_bytes: bytes) ->np.ndarray:
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != 'RGB':
        logger.info(f"Converting image from {image.mode} to RGB")
        image = image.convert('RGB')
    image = image.resize((256, 256)) #study about all these conversions more deeper and further 
    image_array = np.array(image)/255.0 #normalizing 
    image_array = np.expand_dims(image_array, axis = 0) #adding batch dimensions
    

@app.get("/") #SEEE WE use the request headers for updating and all here
async def root():
    return {
        "status" : "healthy",
        "model_loaded" : MODEL is not None, 
        "timestamp" : datetime.now().isoformat()
    }
    
@app.post("/predict")
async def predict(file: UploadFile = File(...)): 
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(400, "File must be an image")
        
        logger.info(f"Processing file : {file.filename}")
        image_bytes = await file.read() #await for multiple requests handling 
        processed_image = preprocess_image(image_bytes) #calling pre process function here
        
        start_time = datetime.now()
        predictions = MODEL.predict(processed_image)
        inference_time = (datetime.now()- start_time).total_seconds()
        
        predicted_class_idx = np.argmax(predictions[0]) #argmax gives the number where the maximum probability lies
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = CLASS_NAMES[predicted_class_idx]
    
        logger.info(f"Prediction: {predicted_class} ({confidence:.2%}) in {inference_time:.3f}s")
        
        
        return {
            "success" : True,
            "prediction" : predicted_class,
            "confidence" : confidence,
            "all_predictions" : {
                CLASS_NAMES[i]: float(predictions[0][i])
                for i in range(len(CLASS_NAMES))
            },
            "inference_time_seconds":inference_time
        }
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(500, f"Prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """
    PRODUCTION PATTERN: Model metadata endpoint
    Essential for monitoring and debugging
    """
    return {
        "model_type": "TensorFlow Keras CNN",
        "classes": CLASS_NAMES,
        "input_shape": [256, 256, 3],
        "model_loaded": MODEL is not None
    }
    
if __name__  == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8080)