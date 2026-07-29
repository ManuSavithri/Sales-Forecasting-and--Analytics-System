from fastapi import FastAPI
from fastapi.responses import JSONResponse
import pandas as pd
import json

app = FastAPI(
    title="Sales Forecast API",
    description="Forecasting API using Prophet",
    version="1.0"
)

# -------------------------------
# Load Forecast
# -------------------------------

forecast_df = pd.read_csv("../models/forecast.csv")
forecast_df["ds"] = pd.to_datetime(forecast_df["ds"], format="%Y-%m-%d")
# Convert dataframe to JSON
forecast_data = forecast_df.to_dict(orient="records")

# -------------------------------
# Load Metrics
# -------------------------------

with open("../models/metrics.json") as f:
    metrics = json.load(f)

# -------------------------------
# Home Endpoint
# -------------------------------

@app.get("/")
def home():

    return {
        "message": "Sales Forecast API is Running",
        "model": metrics["model"],
        "store": metrics["store"]
    }

# -------------------------------
# Forecast Endpoint
# -------------------------------

@app.get("/forecast")
def forecast():

    return JSONResponse(content=forecast_data)

# -------------------------------
# Metrics Endpoint
# -------------------------------

@app.get("/metrics")
def model_metrics():

    return metrics

# -------------------------------
# Health Check
# -------------------------------

@app.get("/health")
def health():

    return {
        "status": "Healthy"
    }