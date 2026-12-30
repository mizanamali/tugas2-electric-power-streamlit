from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Estimasi Konsumsi Daya Listrik", page_icon="⚡", layout="centered")

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "best_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    metadata = joblib.load(BASE_DIR / "metadata.pkl")
    return model, scaler, metadata

model, scaler, metadata = load_artifacts()
best_model_name = metadata["best_model_name"]
features = metadata["features"]

st.title("⚡ Estimasi Konsumsi Daya Listrik Rumah Tangga")
st.caption(f"Model Terbaik: **{best_model_name}** | Dataset: Household Electric Power Consumption")

col1, col2 = st.columns(2)

with col1:
    global_reactive_power = st.number_input("Global Reactive Power (kW)", min_value=0.0, max_value=2.0, value=0.12, step=0.01)
    voltage = st.number_input("Voltage (V)", min_value=200.0, max_value=260.0, value=240.0, step=0.1)
    global_intensity = st.number_input("Global Intensity (A)", min_value=0.0, max_value=50.0, value=4.5, step=0.1)
    sub_metering_1 = st.number_input("Sub Metering 1 - Dapur (Wh)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)
    sub_metering_2 = st.number_input("Sub Metering 2 - Laundry (Wh)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)

with col2:
    sub_metering_3 = st.number_input("Sub Metering 3 - Pemanas Air/AC (Wh)", min_value=0.0, max_value=50.0, value=6.0, step=1.0)
    hour = st.slider("Jam (0–23)", 0, 23, 19)
    day_of_week = st.selectbox("Hari", options=list(range(7)), format_func=lambda x: ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][x])
    month = st.slider("Bulan (1–12)", 1, 12, 6)

if st.button("Hitung Estimasi Daya", type="primary"):
    input_df = pd.DataFrame([{
        "Global_reactive_power": global_reactive_power,
        "Voltage": voltage,
        "Global_intensity": global_intensity,
        "Sub_metering_1": sub_metering_1,
        "Sub_metering_2": sub_metering_2,
        "Sub_metering_3": sub_metering_3,
        "Hour": hour,
        "DayOfWeek": day_of_week,
        "Month": month
    }])[features]

    if best_model_name == "Linear Regression":
        pred = model.predict(scaler.transform(input_df))[0]
    else:
        pred = model.predict(input_df)[0]

    st.success(f"### Estimasi Global Active Power: **{pred:.3f} kW**")
