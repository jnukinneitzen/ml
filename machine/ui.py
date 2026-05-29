import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from datetime import datetime

# --- CONFIG ---
API_URL = "http://127.0.0.1:8000/predict"
CHECKWX_API_KEY = "50c133428c79479f9e05d62f33064ead"

st.set_page_config(page_title="SkyWise Pro | Global Aviation AI", layout="wide")

# --- INITIALIZE SESSION STATE (Crucial for Graphs) ---
if 'multi_data' not in st.session_state:
    st.session_state['multi_data'] = []
if 'last_analysis' not in st.session_state:
    st.session_state['last_analysis'] = {}

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stApp { 
        background-color: black; 
        color: white; 
    }
    .stSidebar {
        background-color: #1e293b; 
        color: white; 
        padding: 20px;
    }
    .stSidebar .stButton>button {
        background-color: #0ea5e9; 
        color: white; 
        border: none; 
        border-radius: 5px; 
        padding: 10px; 
        font-size: 14px;
    }
    .stSidebar .stButton>button:hover {
        background-color: #0284c7;
    }
    .hub-card {
        background-color: #1e293b; 
        border-radius: 15px; 
        padding: 25px; 
        border: 1px solid #374151;
        text-align: center; 
        box-shadow: 0 4px 12px rgba(0,0,0,0.2); 
        margin-bottom: 20px;
    }
    .icao-title { 
        color: #f8fafc; 
        font-size: 1.6rem; 
        font-weight: 800; 
        margin: 0; 
    }
    .vis-value { 
        color: #0ea5e9; 
        font-size: 3rem; 
        font-weight: 900; 
        margin: 10px 0; 
    }
    .ai-value { 
        color: #38bdf8; 
        font-size: 2rem; 
        font-weight: 800; 
        margin: 0; 
    }
    .label { 
        color: #94a3b8; 
        font-size: 0.8rem; 
        font-weight: 700; 
        letter-spacing: 1px; 
    }
    .atc-box { 
        background-color: #1e293b; 
        color: #f8fafc; 
        padding: 20px; 
        border-radius: 10px; 
        border-left: 5px solid #0ea5e9; 
        font-family: 'Courier New', monospace; 
        font-size: 1.1rem;
    }
    .center-title {
        text-align: center; 
        font-size: 2.5rem; 
        font-weight: 900; 
        color: #0ea5e9; 
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HELPERS ---
def get_val(d, f, s, df):
    v = d.get(f, df)
    return v.get(s, df) if isinstance(v, dict) else (v if isinstance(v, (int, float)) else df)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<div class='stSidebar'>", unsafe_allow_html=True)
    st.title("Fleet Control")
    hubs = st.multiselect("Hubs:", ["VIDP", "KJFK", "KLAX", "EGLL", "RJTT", "VABB"], default=["VIDP", "KJFK"])
    if st.button("Sync Live METAR", use_container_width=True):
        try:
            r = requests.get(f"https://api.checkwx.com/metar/{','.join(hubs)}/decoded", headers={'X-API-Key': CHECKWX_API_KEY})
            st.session_state['multi_data'] = r.json().get('data', [])
        except:
            st.error("CheckWX API Connection Failed")
    st.markdown("</div>", unsafe_allow_html=True)

# --- MAIN PAGE ---
st.markdown('<div class="center-title">SKYWISE PRO</div>', unsafe_allow_html=True)

if st.session_state['multi_data']:
    tab1, tab2 = st.tabs(["Overview", "Causal Deep-Dive"])
    
    with tab1:
        cols = st.columns(len(st.session_state['multi_data']))
        for i, data in enumerate(st.session_state['multi_data']):
            icao = data.get('icao', '???')
            c_vis = float(get_val(data, 'visibility', 'miles_float', 10.0))
            dry = (get_val(data, 'temperature', 'celsius', 20)*9/5)+32
            dew = (get_val(data, 'dewpoint', 'celsius', 15)*9/5)+32
            
            try:
                payload = {
                    "DATE": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "WindSpeed": float(get_val(data, 'wind', 'speed_mph', 5)),
                    "WindDirection": float(get_val(data, 'wind', 'degrees', 180)),
                    "StationPressure": float(get_val(data, 'barometer', 'hg', 29.92)),
                    "Precip": 0.0, "DRYBULBTEMPF": dry, "DewPointTempF": dew, "CURRENT_VISIBILITY": c_vis
                }
                res = requests.post(API_URL, json=payload, timeout=2).json()
                ai_vis = f"{res['prediction_miles']} mi"
            except: 
                ai_vis = "SYNC ERR"

            with cols[i]:
                st.markdown(f'''
                    <div class="hub-card">
                        <p class="icao-title">{icao}</p>
                        <p class="label">OBSERVED</p>
                        <p class="vis-value">{c_vis} mi</p>
                        <p class="label" style="color:#0ea5e9">AI FORECAST</p>
                        <p class="ai-value">{ai_vis}</p>
                    </div>''', unsafe_allow_html=True)

    with tab2:
        target_icao = st.selectbox("Select Station for Analysis:", [d.get('icao') for d in st.session_state['multi_data']])
        station = next(d for d in st.session_state['multi_data'] if d.get('icao') == target_icao)
        
        c1, c2 = st.columns([1, 2])
        
        with c1:
            st.write(f"###  {target_icao} Sensors")
            s_dry = round((get_val(station, 'temperature', 'celsius', 20)*9/5)+32, 1)
            s_hum = get_val(station, 'humidity', 'percent', 0)
            st.metric("Temperature", f"{s_dry} °F")
            st.metric("Humidity", f"{s_hum} %")
            
            if st.button("Request ATC Briefing", use_container_width=True):
                
                s_dew = round((get_val(station, 'dewpoint', 'celsius', 15)*9/5)+32, 1)
                s_payload = {
                    "DATE": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "WindSpeed": float(get_val(station, 'wind', 'speed_mph', 5)),
                    "WindDirection": float(get_val(station, 'wind', 'degrees', 180)),
                    "StationPressure": float(get_val(station, 'barometer', 'hg', 29.92)),
                    "Precip": 0.0, "DRYBULBTEMPF": s_dry, "DewPointTempF": s_dew, 
                    "CURRENT_VISIBILITY": float(get_val(station, 'visibility', 'miles_float', 10.0))
                }
                
                with st.spinner("AI Analysis in progress..."):
                    try:
                        r = requests.post(API_URL, json=s_payload)
                        if r.status_code == 200:
                            st.session_state['last_analysis'] = r.json()
                        else:
                            st.error("Backend Error: Check FastAPI terminal")
                    except:
                        st.error("Connection Failed to Backend")

        
        with c2:
            if st.session_state['last_analysis']:
                analysis = st.session_state['last_analysis']
                
                st.write("###  ATC Briefing (LLM)")
                st.markdown(f"<div class='atc-box'>{analysis.get('atc_briefing')}</div>", unsafe_allow_html=True)
                
                st.write("###  SHAP Causal Importance")
                shap_data = analysis.get('shap_values', {})
                if shap_data:
                  
                    df_shap = pd.DataFrame(list(shap_data.items()), columns=['Feature', 'Impact'])
                    
                    df_shap = df_shap.reindex(df_shap.Impact.abs().sort_values(ascending=True).index)
                    
                    fig = px.bar(df_shap, x='Impact', y='Feature', orientation='h', 
                                 color='Impact', color_continuous_scale='RdBu_r',
                                 template="plotly_white")
                    
                    fig.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("SHAP values not returned from backend.")

else:
    st.info("Use the sidebar to select hubs and sync live data.")

st.divider()
st.caption("MLAI project | NSUT | AI-Powered Aviation System")