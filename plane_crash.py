import streamlit as st
import joblib
import pandas as pd

# Load the trained regression model
try:
    model = joblib.load('best_random_forest_regressor_model(1).joblib')
    st.success("✅ Model loaded successfully!")
except FileNotFoundError:
    st.error("❌ Error: Model file not found. Please ensure 'best_random_forest_regressor_model(1).joblib' is in the correct directory.")
    st.stop()

# Define the expected features based on the training data
feature_names = ['Aboard', 'Ground', 'Year', 'Month', 'Day']  # Adjust if your model uses different features

# App title
st.title("🛬 Airplane Crash Fatality Alert System")

st.write("Enter the details of the airplane incident to predict the fatality category.")

# Sidebar for user input
st.sidebar.header("✍️ Incident Details")
input_data = {}

for feature in feature_names:
    if feature in ['Aboard', 'Ground']:
        input_data[feature] = st.sidebar.number_input(f"{feature}", min_value=0.0, value=100.0)
    elif feature == 'Year':
        input_data[feature] = st.sidebar.number_input("Year", min_value=1900, max_value=2100, value=2023)
    elif feature == 'Month':
        input_data[feature] = st.sidebar.number_input("Month", min_value=1, max_value=12, value=1)
    elif feature == 'Day':
        input_data[feature] = st.sidebar.number_input("Day", min_value=1, max_value=31, value=1)

# Predict button
if st.button("🔍 Predict Fatality Category"):
    try:
        input_df = pd.DataFrame([input_data])
        prediction = model.predict(input_df)

        # Debug: show raw output
        st.write(f"Raw model output: {prediction}")

        # If model returns a float (regression), map to category
        value = prediction[0]
        if value <= 0:
            fatality_category = '0'
        elif value <= 20:
            fatality_category = '1-20'
        else:
            fatality_category = '>20'

        st.subheader("📊 Prediction Result")
        st.write(f"The predicted fatality category is: **{fatality_category}**")

        # Alert based on category
        if fatality_category in ['1-20', '>20']:
            st.warning("⚠️ Potential for significant fatalities.")
        elif fatality_category == '0':
            st.info("ℹ️ Potential for low or no fatalities.")
        else:
            st.info("ℹ️ Prediction unclear or outside expected range.")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# Optional footer
st.markdown("---")
st.caption("Developed by Girish • For educational and safety research purposes.")