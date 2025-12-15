#Heart Disease Prediction Using Machine Learning Techniques
# app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

MODEL_PATH = "heart_model.pkl"

@st.cache_data
def load_model(path=MODEL_PATH):
    with open(path, "rb") as f:
        saved = pickle.load(f)
    return saved["model"], saved["columns"]

model, model_columns = load_model()

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("Heart Disease Prediction")
st.write("Enter patient data on the left and press **Predict**. This app uses the same preprocessing used during training.")

# We will reconstruct the input by asking users for values for the raw features.
# Derive a minimal list of raw feature names from model_columns by removing one-hot suffixes.
# (We assume training used get_dummies(drop_first=True) on object columns.)
# To keep the UI reasonable, we'll try to infer numeric vs categorical by looking at column name patterns.

# Heuristic: if column name contains '_' and there are many dummies, treat as categorical options
raw_feature_names = []
# Try simple heuristic: split on first underscore if many one-hot dummies.
for col in model_columns:
    if "_" in col:
        base = col.split("_")[0]
    else:
        base = col
    raw_feature_names.append(base)
raw_feature_names = list(dict.fromkeys(raw_feature_names))  # preserve order, unique

st.sidebar.header("Input values")

# Provide manual override: let user upload CSV with one row matching raw column names
uploaded = st.sidebar.file_uploader("Upload single-row CSV (optional)", type=["csv"])
input_df = None
if uploaded:
    try:
        input_df = pd.read_csv(uploaded)
        if input_df.shape[0] != 1:
            st.sidebar.error("Please upload a CSV with exactly one row (one sample).")
            input_df = None
    except Exception as e:
        st.sidebar.error(f"Could not read uploaded file: {e}")
        input_df = None

# If no upload, collect inputs interactively
if input_df is None:
    user_data = {}
    for feat in raw_feature_names:
        # Apply heuristics for widget type
        # If feature name suggests binary/categorical:
        low_feat = feat.lower()
        if any(k in low_feat for k in ["gender", "smoking", "family", "exercise", "yes", "no", "status"]):
            # give selectbox with typical options; user can type their own in a text input fallback
            if "gender" in low_feat:
                val = st.sidebar.selectbox(feat, options=["Male", "Female", "Other"], index=0)
            elif "smoking" in low_feat:
                val = st.sidebar.selectbox(feat, options=["No", "Yes", "Occasional"])
            elif "exercise" in low_feat:
                val = st.sidebar.selectbox(feat, options=["None", "Light", "Moderate", "Heavy"])
            else:
                val = st.sidebar.selectbox(feat, options=["No", "Yes"])
            user_data[feat] = val
        else:
            # Numeric input
            # Provide a reasonable default range; user can type any number
            val = st.sidebar.number_input(feat, value=0.0, format="%.2f")
            user_data[feat] = val
    input_df = pd.DataFrame([user_data])

st.subheader("Input preview")
st.dataframe(input_df.T)

# Preprocess input to match model columns:
def preprocess_input(df_input, model_columns):
    # Create a copy
    df = df_input.copy()
    # 1) Get dummies for object columns
    df = pd.get_dummies(df, drop_first=True)
    # 2) Ensure all model columns present
    for c in model_columns:
        if c not in df.columns:
            df[c] = 0
    # 3) Keep only model columns in same order
    df = df[model_columns]
    # 4) Fill any na with median (simple)
    df = df.fillna(df.median())
    return df

X = preprocess_input(input_df, model_columns)

st.subheader("Processed features sent to model (first 20 cols shown)")
st.write(X.iloc[0].head(20))

if st.button("Predict"):
    pred = model.predict(X)[0]
    # Try probability if available
    try:
        proba = model.predict_proba(X)[0]
        # find index for predicted class
        classes = model.classes_
        # Convert to dict
        prob_dict = {str(c): float(p) for c, p in zip(classes, proba)}
        st.success(f"Predicted label: **{pred}**")
        st.write("Predicted probabilities:")
        st.json(prob_dict)
    except Exception:
        st.success(f"Predicted label: **{pred}** (probability not available)")

st.markdown("---")
st.markdown("**Notes & improvements:**")
st.markdown("""
- The backend model was trained quickly and currently tends to predict the majority class.
- To improve: handle class imbalance (SMOTE or class weights), tune hyperparameters, and validate preprocessing carefully.
- If you have a validated, better model, upload its pickle and change `MODEL_PATH`.
""")
