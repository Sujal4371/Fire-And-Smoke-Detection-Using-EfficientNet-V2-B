# api.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn, json, numpy as np
from PIL import Image
import io, tensorflow as tf

MODEL_PATH = "fire_smoke_detection_model.h5"
CLASS_INDICES_PATH = "class_indices.json"
IMG_SIZE = (224, 224)

app = FastAPI(title="Fire/Smoke Detector API")
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_INDICES_PATH) as f:
    class_map = json.load(f)
idx_to_class = {v: k for k, v in class_map.items()}

def predict_image_bytes(image_bytes: bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    x = np.expand_dims(np.array(img) / 255.0, axis=0)
    preds = model.predict(x)[0]
    top_idx = int(np.argmax(preds))
    return {
        "prediction": idx_to_class[top_idx],
        "confidence": float(preds[top_idx]),
        "confidences": {idx_to_class[i]: float(preds[i]) for i in range(len(preds))}
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    try:
        result = predict_image_bytes(image_bytes)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
