import pandas as pd
import joblib 
import streamlit as st

model = joblib.load("KNN_Heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Heart Stroke Prediction 💗")
st.markdown("Provide the following details : ")

age = st.slider("Age",18,100,40)
sex = st.selectbox("SEX",['M','F'])
chest_pain = st.selectbox("Chest Pain Type",["ATA","NAP","TA","ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)",80,200,120)
cholesterol = st.number_input("Cholesterol (mg/dL)",100,600,200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL" , [0,1])
resting_ecg = st.selectbox("Resting ECG ",["Noraml","ST","LVH"])
max_hr = st.slider("Max Heart Rate",60,220,150)
exercise_angina = st.selectbox("Exercise Induced Angina",["Y","N"])
old_peak = st.slider("Oldpeak (ST Depression)",0.0,6.0,1.0)
st_slope = st.selectbox("ST Slope",["Up","Flat","Down"])


if st.button("Predict"):
    raw_input = {
    'Age': age,
    'RestingBP': resting_bp,
    'Cholesterol': cholesterol,
    'FastingBS': fasting_bs,
    'MaxHR': max_hr,
    'Oldpeak': old_peak,
    'Sex_' + str(sex): 1,
    'ChestPainType_' + str(chest_pain): 1,
    'RestingECG_' + str(resting_ecg): 1,
    'ExerciseAngina_' + str(exercise_angina): 1,
    'ST_Slope_' + str(st_slope): 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in columns :
        if col not in input_df.columns :
            input_df[col] = 0

    input_df = input_df [ columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]


    if prediction == 1 :
        st.error("⚠️ High Risk of Heart Disease")
    else :
        st.success("✅ Low Risk of Heart Disease")