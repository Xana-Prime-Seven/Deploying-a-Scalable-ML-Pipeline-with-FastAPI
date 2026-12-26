"""FastAPI service for the trained Census income model."""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.data import CAT_FEATURES, apply_label, process_data
from ml.model import inference, load_model


class Data(BaseModel):
    age: int = Field(..., examples=[37])
    workclass: str = Field(..., examples=["Private"])
    fnlgt: int = Field(..., examples=[178356])
    education: str = Field(..., examples=["HS-grad"])
    education_num: int = Field(..., examples=[10], alias="education-num")
    marital_status: str = Field(
        ..., examples=["Married-civ-spouse"], alias="marital-status"
    )
    occupation: str = Field(..., examples=["Prof-specialty"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(..., examples=[0], alias="capital-gain")
    capital_loss: int = Field(..., examples=[0], alias="capital-loss")
    hours_per_week: int = Field(..., examples=[40], alias="hours-per-week")
    native_country: str = Field(..., examples=["United-States"], alias="native-country")


MODEL_DIR = Path(__file__).resolve().parent / "model"
encoder = load_model(MODEL_DIR / "encoder.pkl")
model = load_model(MODEL_DIR / "model.pkl")

app = FastAPI(title="Census Income Prediction API")


@app.get("/")
def get_root():
    """Return a welcome message."""
    return {"message": "Welcome to the Census Income Prediction API!"}


@app.post("/data/")
def post_inference(data: Data):
    """Predict whether one census record is above the $50K threshold."""
    data_dict = data.model_dump(by_alias=True)
    frame = pd.DataFrame([data_dict])
    features, _, _, _ = process_data(
        frame, categorical_features=CAT_FEATURES, training=False,
        encoder=encoder,
    )
    return {"result": apply_label(inference(model, features))}
