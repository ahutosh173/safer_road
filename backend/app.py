from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pickle
import numpy as np
import os

app = FastAPI()

# CORS (keep open for development; restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load CatBoost model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_catboost1.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

@app.post("/submit")
async def receive_form(request: Request):
    data = await request.json()

    feature_order = [
        'road_type', 'num_lanes', 'curvature', 'speed_limit', 'lighting',
        'weather', 'road_signs_present', 'public_road', 'time_of_day',
        'holiday', 'school_season', 'num_reported_accidents'
    ]

    input_vector = [data.get(feature) for feature in feature_order]
    input_array = np.array([input_vector])

    prediction = model.predict(input_array)[0]

    return {
        "status": "success",
        "prediction": float(prediction),
        "received_data": data
    }

# Path to frontend folder
frontend_dir = os.path.join(os.path.dirname(__file__), "../frontend")

# Serve static files (optional)
app.mount("/frontend", StaticFiles(directory=frontend_dir), name="frontend")

# Serve interface.html as home page
@app.get("/")
async def serve_home():
    return FileResponse(os.path.join(frontend_dir, "interface.html"))
