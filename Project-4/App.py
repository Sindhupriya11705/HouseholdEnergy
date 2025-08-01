# energy_api_fastapi.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pymongo import MongoClient
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client["EnergyDB"]
data_col = db["EnergyData"]
metrics_col = db["ModelMetrics"]
predictions_col = db["Predictions"]

model = None
model_path = "energy_model.pkl"

# Load model if exists
if os.path.exists(model_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)

class EnergyInput(BaseModel):
    Global_reactive_power: float
    Voltage: float
    Global_intensity: float
    Sub_metering_1: int
    Sub_metering_2: int
    Sub_metering_3: int
    hour: int

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload_csv")
def upload_csv(file: UploadFile = File(...)):
    try:
        file.file.seek(0)
        df = pd.read_csv(file.file)
        if "Global_active_power" not in df.columns:
            raise ValueError("CSV must contain 'Global_active_power' column")

        df_records = df.to_dict(orient="records")

        data_col.delete_many({})
        data_col.insert_many(df_records)
        df.to_csv("energy_data.csv", index=False)

        return {"message": "CSV uploaded and stored", "records": len(df_records)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/getdata")
def get_all_data():
    result = []
    for doc in data_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return result

@app.get("/trainmodel")
def train_model():
    global model
    if not os.path.exists("energy_data.csv"):
        raise HTTPException(status_code=400, detail="CSV file not uploaded")

    df = pd.read_csv("energy_data.csv")
    features = [
        "Global_reactive_power", "Voltage", "Global_intensity",
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "hour"
    ]
    target = "Global_active_power"

    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    metrics_col.delete_many({})
    metrics_col.insert_one({
        "model": "RandomForestRegressor",
        "mean_squared_error": mse,
        "r2_score": r2
    })

    return {"message": "Model trained and metrics saved", "mse": mse, "r2_score": r2}

@app.get("/getModelData")
def get_model_metrics():
    result = []
    for doc in metrics_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return result

@app.post("/predict")
def predict(input_data: EnergyInput):
    global model
    if model is None:
        raise HTTPException(status_code=400, detail="Model not trained yet")

    features = np.array([[
        input_data.Global_reactive_power,
        input_data.Voltage,
        input_data.Global_intensity,
        input_data.Sub_metering_1,
        input_data.Sub_metering_2,
        input_data.Sub_metering_3,
        input_data.hour
    ]])

    prediction = float(model.predict(features)[0])
    mongo_data = input_data.dict()
    mongo_data["predicted_global_active_power"] = prediction
    result = predictions_col.insert_one(mongo_data)

    return {
        "prediction": round(prediction, 3),
        "mongo_id": str(result.inserted_id),
        "input": input_data.dict()
    }

@app.get("/getPredictionData")
def get_predictions():
    result = []
    for doc in predictions_col.find():
        doc['_id'] = str(doc['_id'])
        result.append(doc)
    return result
