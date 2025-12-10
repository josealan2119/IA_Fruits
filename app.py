from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = FastAPI()

# Cargar modelo
model = tf.keras.models.load_model("model/modelo_frutas_optimo.keras")

# Cargar nombres de clases
with open("model/classes.txt", "r") as f:
    class_names = f.read().split(",")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("RGB")
    img = img.resize((224, 224))

    x = np.array(img)
    x = preprocess_input(x)
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)[0]
    index = np.argmax(preds)

    return {
        "fruta": class_names[index],
        "confianza": float(preds[index])
    }
