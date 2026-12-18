import os
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import sys

from fastapi import FastAPI, HTTPException
#Tengo q agregar esto para que reconozca el src aunque ejecute el api desde la carpeta api.
#La otra opcion es ejecutar el api desde la carpeta src. No sé que es mejor.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.prediction_service import predict_churn_df, get_expected_columns


# -----------------------------
# 1. Definición del esquema de entrada
# -----------------------------

class CustomerFeatures(BaseModel):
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


# -----------------------------
# 2. Carga del modelo entrenado
# -----------------------------

@lru_cache()
def load_model():
    """
    Carga el modelo entrenado (pipeline completo) desde la carpeta models.

    Uso de lru_cache para que se cargue una sola vez por proceso.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    model_path = os.path.join(project_root, "models", "churn_model.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo en: {model_path}")

    model = joblib.load(model_path)
    return model


# -----------------------------
# 3. Inicialización de la app FastAPI
# -----------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="API para predecir la probabilidad de churn de clientes de telecomunicaciones.",
    version="1.0.0",
)


# -----------------------------
# 4. Endpoints
# -----------------------------

@app.get("/")
def read_root():
    return {"message": "API de churn operativa. Use POST /predict_churn para obtener predicciones."}


@app.post("/predict_churn")
def predict_churn(customer: CustomerFeatures):
    """
    Recibe las características de un cliente y devuelve:

    - probabilidad de churn (entre 0 y 1)
    - predicción binaria (0 = no churn, 1 = churn)
    - etiqueta de riesgo cualitativa
    """
    try:
        model = load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Train the model first: python -m src.train_model") from exc

    # Convertir el objeto Pydantic a DataFrame de una fila
    customer_df = pd.DataFrame([customer.model_dump()])

    try:
        results = predict_churn_df(customer_df, model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error interno del servidor.")
    
    resultado = results.iloc[0]  # Solo una fila

    return {
        "churn_probability": float(resultado["churn_probability"]),
        "churn_prediction": int(resultado["churn_prediction"]),
        "risk_label": resultado["risk_label"],
    }
