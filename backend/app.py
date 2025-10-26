from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the pickled CatBoost model once on startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_catboost1.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

@app.post("/submit")
async def receive_form(request: Request):
    data = await request.json()

    # Prepare input for the model in order expected by your model
    feature_order = [
        'road_type', 'num_lanes', 'curvature', 'speed_limit', 'lighting',
        'weather', 'road_signs_present', 'public_road', 'time_of_day',
        'holiday', 'school_season', 'num_reported_accidents'
    ]

    input_vector = []
    for feature in feature_order:
        value = data.get(feature)
        input_vector.append(value)

    input_array = np.array([input_vector])

    # Predict with CatBoost model
    prediction = model.predict(input_array)[0]

    return {
        "status": "success",
        "prediction": float(prediction),
        "received_data": data
    }

frontend_dir = os.path.join(os.path.dirname(__file__), "../frontend")
app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")
@app.get("/")
async def serve_home():
    return FileResponse(os.path.join(frontend_dir, "interface.html"))
