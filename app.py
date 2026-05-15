import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Title
st.title("IMDb Sentiment Analysis")

# Input
review = st.text_area("Enter Movie Review")

# Prediction
if st.button("Predict"):

    prediction = model.predict([review])[0]

    if prediction == 1:
        st.success("Positive Review ")
    else:
        st.error("Negative Review ")