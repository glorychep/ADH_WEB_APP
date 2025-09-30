import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

# =========================
# App Styling
# =========================
st.set_page_config(page_title="AHD Prediction App", page_icon="🩺", layout="wide")

# CSS with background image + gradient overlay
st.markdown(
    """
    <style>
    /* Background with gradient + image overlay */
    .main {
        background: linear-gradient(rgba(224, 247, 250, 0.9), rgba(255,255,255,0.9)), 
                    url("https://www.transparenttextures.com/patterns/medical.png");
        background-size: cover;
        background-attachment: fixed;
        padding: 20px;
    }

    /* Title styling */
    .title {
        text-align: center;
        font-size: 42px !important;
        color: #00695c;
        font-weight: bold;
        margin-bottom: 10px;
    }

    /* Subtitle styling */
    .subtitle {
        text-align: center;
        font-size: 18px !important;
        color: #004d40;
        margin-bottom: 40px;
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(90deg, #26a69a, #2ecc71);
        color: white;
        border-radius: 12px;
        height: 3em;
        width: 100%;
        font-size: 18px;
        transition: 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2ecc71, #26a69a);
        transform: scale(1.03);
    }

    /* Prediction card */
    .prediction-card {
        padding: 25px;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.85);
        text-align: center;
        margin-top: 20px;
        box-shadow: 2px 2px 12px rgba(0,0,0,0.15);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #b2dfdb, #e0f2f1);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# App Header
# =========================
st.markdown('<p class="title">🩺 AHD Prediction App</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Predict the likelihood of Advanced HIV Disease (AHD) using key patient features</p>', unsafe_allow_html=True)

# =========================
# Load Model
# =========================
try:
    pipeline = joblib.load("AHD_useful_features.pkl")
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# =========================
# Features
# =========================
useful_features = [
    "Age at reporting",
    "Sex",
    "Weight_kg",
    "Height_cm",
    "Last WHO Stage",
    "Last_VL_cat",
    "Latest CD4 Result",
    "days_on_art"
]

categorical_useful = ['Sex', 'Last WHO Stage', 'Last_VL_cat', 'Latest CD4 Result']
numerical_useful = ['Age at reporting', 'Weight_kg', 'Height_cm', 'days_on_art']

# =========================
# Sidebar Inputs
# =========================
st.sidebar.header("🧑‍⚕️ Patient Input Features")

input_data = {}

for feature in useful_features:
    if feature == "Age at reporting":
        input_data[feature] = st.sidebar.number_input("Age at reporting", 0, 100, 30)
    elif feature == "Sex":
        input_data[feature] = st.sidebar.selectbox("Sex", ["M", "F", "Other", "missing"])
    elif feature == "Weight_kg":
        input_data[feature] = st.sidebar.number_input("Weight (kg)", 20.0, 150.0, 60.0, format="%f")
    elif feature == "Height_cm":
        input_data[feature] = st.sidebar.number_input("Height (cm)", 100.0, 200.0, 170.0, format="%f")
    elif feature == "Last WHO Stage":
        input_data[feature] = st.sidebar.selectbox("Last WHO Stage", ["1", "2", "3", "4", "missing"])
    elif feature == "Last_VL_cat":
        input_data[feature] = st.sidebar.selectbox("Last VL Category", ["suppressed", "unsuppressed", "missing"])
    elif feature == "Latest CD4 Result":
        input_data[feature] = st.sidebar.text_input("Latest CD4 Result", "")
    elif feature == "days_on_art":
        input_data[feature] = st.sidebar.number_input("Days on ART", 0, 10000, 365)
    else:
        input_data[feature] = st.sidebar.text_input(feature, "")

# Convert to DataFrame
input_df = pd.DataFrame([input_data])
input_df = input_df[useful_features]

# =========================
# Prediction Section
# =========================
st.subheader("📊 Prediction Result")

if st.button("🔮 Predict"):
    try:
        prediction = pipeline.predict(input_df)
        prediction_proba = pipeline.predict_proba(input_df)[:, 1]

        result = "AHD" if prediction[0] == 1 else "No AHD"
        prob = prediction_proba[0]

        st.markdown(
            f"""
            <div class="prediction-card">
                <h3>Prediction: <span style="color:#00796b">{result}</span></h3>
                <p><b>Probability of AHD:</b> {prob:.2%}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if prediction[0] == 1:
            st.warning("⚠️ This patient is predicted to have AHD.")
        else:
            st.success("✅ This patient is predicted to not have AHD.")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        st.write("Input DataFrame:")
        st.write(input_df)
