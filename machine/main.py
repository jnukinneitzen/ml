import os
import joblib
import numpy as np
import pandas as pd
import shap  
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import InferenceClient

# --- DB IMPORT FALLBACK ---
try:
    from database import save_prediction
except ImportError:
    def save_prediction(data, cluster, pred): return "local_dev_mode"

app = FastAPI(title="SkyWise Pro: Aviation Expert System")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- LLM CLIENT (Mistral 7B) ---
HF_TOKEN = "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"
hf_client = InferenceClient(token=HF_TOKEN, model="mistralai/Mistral-7B-Instruct-v0.2")

# --- PATH CONFIGURATION ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(CURRENT_DIR, "models")
EXPERTS_DIR = os.path.join(MODELS_DIR, "experts")

# Feature Definitions
KM_FEATURES = ['StationPressure', 'WindSpeed', 'Wind_Cos', 'new_feat', 'month_cos', 'hour_cos']
EXPERT_FEATURES = ['WindSpeed', 'WindDirection', 'StationPressure', 'Precip', 
                   'month_cos', 'hour_cos', 'Wind_Cos', 'Visibility_Lag1', 
                   'Visibility_Trend', 'new_feat']

last_visibility_observed = {}

# --- MODEL LOADING ---
try:
    kmeans_model = joblib.load(os.path.join(MODELS_DIR, "final_kmeans.pkl"))
    kmeans_scaler = joblib.load(os.path.join(MODELS_DIR, "kmeans_scaler.pkl"))
    experts = {i: joblib.load(os.path.join(EXPERTS_DIR, f"expert_cluster_{i}.pkl")) for i in [0, 1]}
    scalers = {i: joblib.load(os.path.join(EXPERTS_DIR, f"scaler_cluster_{i}.pkl")) for i in [0, 1]}
    explainers = {i: shap.TreeExplainer(experts[i]) for i in [0, 1]}
    print(f"✅ SkyWise Engine Online. Path: {MODELS_DIR}")
except Exception as e:
    print(f"❌ Initialization Error: {e}")

class WeatherInput(BaseModel):
    DATE: str 
    WindSpeed: float
    WindDirection: float
    StationPressure: float
    Precip: float
    DRYBULBTEMPF: float
    DewPointTempF: float
    CURRENT_VISIBILITY: float 

@app.post("/predict")
async def predict_visibility(data: WeatherInput):
    global last_visibility_observed
    try:
        # 1. Feature Engineering
        dt = datetime.strptime(data.DATE, "%Y-%m-%d %H:%M:%S")
        month_cos, hour_cos = np.cos(2 * np.pi * dt.month / 12), np.cos(2 * np.pi * dt.hour / 24)
        wind_cos = np.cos(data.WindDirection * (np.pi / 180))
        new_feat = data.DRYBULBTEMPF - data.DewPointTempF
        
        # Track Lag per request (Simplified)
        calc_lag = last_visibility_observed.get('val', data.CURRENT_VISIBILITY)
        calc_trend = data.CURRENT_VISIBILITY - calc_lag
        last_visibility_observed['val'] = data.CURRENT_VISIBILITY

        # 2. MoE Routing (K-Means)
        km_df = pd.DataFrame([[data.StationPressure, data.WindSpeed, wind_cos, new_feat, month_cos, hour_cos]], columns=KM_FEATURES)
        cluster_id = int(kmeans_model.predict(kmeans_scaler.transform(km_df))[0])

        # 3. Expert Inference
        rf_df = pd.DataFrame([[data.WindSpeed, data.WindDirection, data.StationPressure, data.Precip, 
                               month_cos, hour_cos, wind_cos, calc_lag, calc_trend, new_feat]], columns=EXPERT_FEATURES)
        prediction = float(experts[cluster_id].predict(scalers[cluster_id].transform(rf_df))[0])

        # 4. SHAP Explanation

        # We need to ensure we get a 1D array of values
        raw_shap_vals = explainers[cluster_id].shap_values(scalers[cluster_id].transform(rf_df))
        
        # Robust Flattening: Handles different SHAP output formats (XGB vs RF)
        if isinstance(raw_shap_vals, list):
            # For Multi-class or certain RF versions
            shap_array = np.array(raw_shap_vals[0])
        else:
            shap_array = np.array(raw_shap_vals)
            
        # Ensure it's 1D (takes the first row of the prediction)
        if len(shap_array.shape) > 1:
            shap_array = shap_array[0]

        # Create the dictionary for Plotly
        shap_dict = {str(feat): float(val) for feat, val in zip(EXPERT_FEATURES, shap_array)}
        
        # Identify the primary threat (The most negative impact on visibility)
        threat_idx = np.argmin(shap_array)
        primary_threat = EXPERT_FEATURES[threat_idx]

        # 5. Prescriptive LLM Recommendation
        sev = "CAUTION" if prediction < 5 else "STABLE"
        prompt = f"<s>[INST] Context: Aviation Safety Analyst. Visibility: {prediction:.2f}mi, Threat: {primary_threat}, Status: {sev}. Task: Give 1 technical reason for degradation and 1 actionable pilot recommendation. [/INST]</s>"
        
        try:
            atc_msg = hf_client.text_generation(prompt, max_new_tokens=90, temperature=0.1).strip()
        except:
            primary_threat_dict={'WindSpeed':'Wind Speed', 'WindDirection':'Wind Direction', 'StationPressure':'Station Pressure', 'Precip':'Precipitation', 'month_cos':'Season', 'hour_cos':"Time", 'Wind_Cos':"Wind Direction", 'Visibility_Lag1':"Past Visibility", 'Visibility_Trend':"Previous precedents in Visibility", 'new_feat':"Temperature Coeefcient"

}
            atc_msg = f"Recommendation: {primary_threat_dict[primary_threat]} impacting visibility ({prediction:.2f}mi). Advise VFR-to-IFR transition and check alternate fuel reserves."

        # 6. RETURN EVERYTHING
        return {
            "prediction_miles": round(prediction, 2),
            "cluster": cluster_id,
            "root_cause": primary_threat,
            "shap_values": shap_dict, # Clean dict for ui.py
            "atc_briefing": atc_msg
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))