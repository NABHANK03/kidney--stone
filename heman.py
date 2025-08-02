import streamlit as st
import pickle
import numpy as np

st.title("Kidney Stone Detection App")
st.write("Enter urine chemistry values to predict the likelihood of a kidney stone.")

# Load model and scaler
with open('kidney_stone_model.pkl', 'rb') as f:
    bundle = pickle.load(f)
    model = bundle['model']
    scaler = bundle['scaler']

# Input form
with st.form("prediction_form"):
    gravity = st.number_input("Specific Gravity", min_value=1.0, max_value=1.04, step=0.001)
    ph = st.number_input("pH", min_value=4.0, max_value=8.0, step=0.01)
    osmo = st.number_input("Osmolality", min_value=100, max_value=1300, step=1)
    cond = st.number_input("Conductivity", min_value=5.0, max_value=40.0, step=0.1)
    urea = st.number_input("Urea", min_value=10, max_value=700, step=1)
    calc = st.number_input("Calcium", min_value=0.1, max_value=15.0, step=0.01)
    submitted = st.form_submit_button("Predict")

if submitted:
    X_user = scaler.transform([[gravity, ph, osmo, cond, urea, calc]])
    pred = model.predict(X_user)[0]
    proba = model.predict_proba(X_user)[0][1]
    if pred:
        st.error(f"⚠️ Kidney stone risk detected! (Probability: {proba:.2f})")
    else:
        st.success(f"No kidney stone risk detected. (Probability: {proba:.2f})")
