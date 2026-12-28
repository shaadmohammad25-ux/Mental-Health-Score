from pathlib import Path
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal


BASE_DIR = Path(__file__).resolve().parent

# Load your existing ML model
model = joblib.load(BASE_DIR / "Mental_Health_Model.pkl")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Input validation
class InputData(BaseModel):

    Age: int = Field(..., gt=0, le=100)

    Gender: str

    Country: str

    Academic_Level: Literal[
        'High School',
        'Undergraduate',
        'Graduate',
        'Postgraduate'
    ]

    Most_Used_Platform: Literal[
        'Facebook',
        'LinkedIn',
        'Instagram',
        'Snapchat',
        'Twitter',
        'YouTube',
        'TikTok',
        'LINE',
        'KakaoTalk',
        'VKontakte',
        'WhatsApp',
        'WeChat'
    ]

    Purpose_Of_Use: Literal[
        'Networking',
        'Education',
        'Entertainment',
        'News'
    ]

    Avg_Daily_Usage_Hours: float = Field(..., ge=0, le=24)

    Daily_Unlocks: int = Field(..., ge=0)

    Study_Hours: float = Field(..., ge=0, le=24)

    Physical_Activity_Hours: float = Field(..., ge=0, le=24)

    Sleep_Hours_Per_Night: float = Field(..., ge=0, le=24)

    Stress_Level: Literal[
        'Medium',
        'Low',
        'Very High',
        'High'
    ]


# Prediction response
class PredictionResponse(BaseModel):
    prediction: float


# Countries from your notebook
top_contries = [
    'Other',
    'India',
    'USA',
    'Canada',
    'Australia',
    'UK',
    'Germany',
    'Mexico',
    'Turkey',
    'France'
]


@app.get("/")
def read_root():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/index.html")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def serve_style():
    return FileResponse(BASE_DIR / "style.css")


@app.get("/script.js")
def serve_script():
    return FileResponse(BASE_DIR / "script.js")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: InputData):

    # Group countries exactly as in your ML project
    country = input_data.Country.strip()
    country_group = country if country in top_contries else 'Other'

    # Create input DataFrame using ONLY training features
    input_row = pd.DataFrame([{

        'Study_Hours': input_data.Study_Hours,

        'Avg_Daily_Usage_Hours': input_data.Avg_Daily_Usage_Hours,

        'Daily_Unlocks': input_data.Daily_Unlocks,

        'Sleep_Hours_Per_Night': input_data.Sleep_Hours_Per_Night,

        'Physical_Activity_Hours': input_data.Physical_Activity_Hours,

        'Stress_Level': input_data.Stress_Level,

        'Gender': input_data.Gender,

        'Academic_Level': input_data.Academic_Level,

        'Most_Used_Platform': input_data.Most_Used_Platform,

        'Purpose_Of_Use': input_data.Purpose_Of_Use,

        'Grouped_contries': country_group

    }])

    # Predict using your existing model
    prediction = model.predict(input_row)[0]

    return PredictionResponse(
        prediction=round(float(prediction), 2)
    )
