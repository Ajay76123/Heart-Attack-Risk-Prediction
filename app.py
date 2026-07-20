
# create environment for windows
# python -m venv myenv
# activate environment
# myenv\Scripts\activate
# pip install streamlit scikit-learn pandas seaborn numpy
# streamlit run app.py



import pickle
import streamlit as st
import pandas as pd

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Heart Attack Risk Classification",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Attack Risk Classification App")

# -------------------------------
# Load Saved Files
# -------------------------------
# Load trained model
with open("models/xgboost_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load feature names
with open("models/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)
# -------------------------------
# User Inputs
# -------------------------------

Age = st.number_input("Age", min_value=20, max_value=100, value=25)

RestingBP = st.number_input(
    "Resting Blood Pressure",
    min_value=0,
    max_value=250,
    value=120
)

Cholesterol = st.number_input(
    "Cholesterol",
    min_value=0,
    max_value=650,
    value=200
)

MaxHR = st.number_input(
    "Maximum Heart Rate",
    min_value=60,
    max_value=250,
    value=150
)

Oldpeak = st.number_input(
    "Oldpeak",
    min_value=-3.0,
    max_value=7.0,
    value=1.0
)

FastingBS = st.selectbox(
    "Fasting Blood Sugar",
    (0,1)
)

ChestPainType = st.selectbox(
    "Chest Pain Type",
    ("ATA","NAP","ASY","TA")
)

RestingECG = st.selectbox(
    "Resting ECG",
    ("Normal","ST","LVH")
)

ExerciseAngina = st.selectbox(
    "Exercise Angina",
    ("N","Y")
)

ST_Slope = st.selectbox(
    "ST Slope",
    ("Up","Flat","Down")
)

Gender = st.selectbox(
    "Gender",
    ("M","F")
)

# -------------------------------
# Manual Encoding
# -------------------------------

sex = 1 if Gender == "M" else 0

exerciseAngina = 1 if ExerciseAngina == "Y" else 0

ChestPainType_ASY = 1 if ChestPainType == "ASY" else 0
ChestPainType_ATA = 1 if ChestPainType == "ATA" else 0
ChestPainType_NAP = 1 if ChestPainType == "NAP" else 0
ChestPainType_TA = 1 if ChestPainType == "TA" else 0

RestingECG_LVH = 1 if RestingECG == "LVH" else 0
RestingECG_Normal = 1 if RestingECG == "Normal" else 0
RestingECG_ST = 1 if RestingECG == "ST" else 0

st_Slope_dict = {
    "Up":0,
    "Down":1,
    "Flat":2
}

st_Slope = st_Slope_dict[ST_Slope]

# -------------------------------
# Create Input DataFrame
# -------------------------------

input_features = pd.DataFrame({

    "Age":[Age],
    "RestingBP":[RestingBP],
    "Cholesterol":[Cholesterol],
    "FastingBS":[FastingBS],
    "MaxHR":[MaxHR],
    "Oldpeak":[Oldpeak],

    "sex":[sex],
    "exerciseAngina":[exerciseAngina],

    "RestingECG_LVH":[RestingECG_LVH],
    "RestingECG_Normal":[RestingECG_Normal],
    "RestingECG_ST":[RestingECG_ST],

    "ChestPainType_ASY":[ChestPainType_ASY],
    "ChestPainType_ATA":[ChestPainType_ATA],
    "ChestPainType_NAP":[ChestPainType_NAP],
    "ChestPainType_TA":[ChestPainType_TA],

    "st_Slope":[st_Slope]

})

# -------------------------------
# Scale Numerical Features
# -------------------------------

numerical_columns = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "MaxHR",
    "Oldpeak"
]

input_features[numerical_columns] = scaler.transform(
    input_features[numerical_columns]
)

# -------------------------------
# Arrange Columns
# -------------------------------

input_features = input_features[feature_names]

# -------------------------------
# Prediction
# -------------------------------

if st.button("Predict"):

    prediction = model.predict(input_features)[0]

    probability = model.predict_proba(input_features)[0]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("⚠️ High Risk of Heart Attack")

        st.metric(
            "Risk Probability",
            f"{probability[1]*100:.2f}%"
        )

    else:

        st.success("✅ Low Risk of Heart Attack")

        st.metric(
            "Risk Probability",
            f"{probability[0]*100:.2f}%"
        )