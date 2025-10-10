import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load trained model and scaler
model, pt_bhk, pt_size, pt_rent = pickle.load(open('trained_model.sav', 'rb'))

st.title("House Rent Prediction App")
st.write("Enter the details below to predict the house rent (in ₹).")

# Input fields
bhk = st.number_input("Number of Bedrooms (BHK):", min_value=1, max_value=10, value=2)
size = st.number_input("House Size (sq.ft):", min_value=200, max_value=5000, value=1000)
city = st.selectbox("City:", ["Bangalore", "Mumbai", "Delhi", "Chennai", "Kolkata"])
furnishing = st.selectbox("Furnishing Status:", ["Unfurnished", "Semi-Furnished", "Furnished"])

# Convert inputs to DataFrame (as model expects)
input_dict = {
    'BHK': [bhk],
    'Size': [size],
    'City_' + city: [1],
    'Furnishing Status_' + furnishing: [1]
}

# Get all columns from training data
X_columns = pickle.load(open('model_columns.pkl', 'rb'))  # saved list of all training columns

# Create DataFrame with all required columns
input_df = pd.DataFrame(0, index=[0], columns=X_columns)
for col in input_dict:
    if col in input_df.columns:
        input_df[col] = input_dict[col]

# Apply transformations
input_df['BHK_transformed'] = pt_bhk.transform(input_df[['BHK']])
input_df['Size_transformed'] = pt_size.transform(input_df[['Size']])

features_scaled = input_df[X_columns].values  # final features for prediction

# Prediction
if st.button("Predict Rent"):
    pred_transformed = model.predict(features_scaled)
    pred_rent = pt_rent.inverse_transform(pred_transformed.reshape(-1, 1))
    st.success(f"Estimated Rent: ₹{pred_rent[0][0]:,.0f}")
