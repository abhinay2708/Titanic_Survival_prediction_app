import numpy as np
import pickle
import streamlit as st

# Load trained model and scaler
model, scaler = pickle.load(open("titanic_model.pkl", "rb"))

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢", layout="centered")
st.title("Titanic Survival Prediction App")
st.write("Enter Passenger Details to predict Survival chance.")

# Passenger Details Input
pclass = st.selectbox("Passenger Class (1=First, 2=Second, 3=Third)", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.slider("Age", 0, 80, 25)
sib_sp = st.number_input("Number of Siblings/Spouses aboard", 0, 8, 0)
par_ch = st.number_input("Number of Parents/Children aboard", 0, 6, 0)
fare = st.slider("Ticket Fare", 0, 500, 50)

sex = 1 if sex.lower() == "female" else 0


# Arrange features 
features = np.array([[pclass, sex, age, sib_sp, par_ch, fare]])

# Apply scaling to Age & Fare 
features[:, [2, 5]] = scaler.transform(features[:, [2, 5]])

# Predict
if st.button("Predict Survival"):
    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1]
    
    if prediction[0] == 1:
        st.success(f"Survived! (Probability: {probability:.2f})")
    else:
        st.error(f"Did not survive. (Probability: {probability:.2f})")
