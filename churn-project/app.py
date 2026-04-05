from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

app = FastAPI()
model = joblib.load("churn_model.pkl")

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def home():
    return {"message":"Churn Prediction API Running"}

@app.post("/predict")
def predict(data: CustomerData):
    input_dict = data.dict()
    df = pd.DataFrame([input_dict])
    df = pd.get_dummies(df)
    model_columns = joblib.load("columns.pkl")
    df = df.reindex(columns=model_columns, fill_value=0)
    prediction = model.predict(df)
    return {"churn": int(prediction[0])}