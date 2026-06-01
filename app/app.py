import streamlit as st
import pickle
import numpy as np

model = pickle.load(
    open("models/credit_model.pkl", "rb")
)

st.title("Credit Scoring Model")

age = st.number_input("Age")
income = st.number_input("Income")
loan = st.number_input("Loan Amount")
history = st.selectbox("Credit History", [0, 1])
employment = st.number_input("Employment Length")
dti = st.number_input("Debt To Income Ratio")
existing = st.number_input("Existing Loans")

if st.button("Predict"):
    data = np.array([
        [age, income, loan,
         history, employment,
         dti, existing]
    ])

    result = model.predict(data)

    if result[0] == 1:
        st.success("Low Credit Risk")
    else:
        st.error("High Credit Risk")