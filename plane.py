import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
import plotly.express as px

# --- 1. Load Models and Assets ---
MODEL_PATH = "xgboost_model.joblib"
ENCODER_PATH = "label_encoder.joblib"

@st.cache_resource
def load_assets():
    """Loads the pre-trained XGBoost model (RandomizedSearchCV) and the LabelEncoder."""
    model = None
    encoder = None
    
    # 1. Load XGBoost Model (Expected to be RandomizedSearchCV object)
    try:
        model = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(f"Error: Model file not found at {MODEL_PATH}.")
    except Exception as e:
        st.error(f"Error loading the XGBoost model: {e}")

    # 2. Load LabelEncoder (for human-readable output)
    try:
        encoder = joblib.load(ENCODER_PATH)
    except FileNotFoundError:
        st.error(f"Error: LabelEncoder file not found at {ENCODER_PATH}.")
    except Exception as e:
        st.error(f"Error loading the LabelEncoder: {e}")
        
    # Check if we successfully loaded the encoder to create the labels mapping
    if encoder is not None:
        # Create a definitive map using the loaded classes_ array
        classes = encoder.classes_
        outcome_labels = {i: str(label) for i, label in enumerate(classes)}
        # Set colors based on inferred risk (index 0 is lowest risk string, etc.)
        # This assumes the LabelEncoder output is naturally ordered by risk severity.
        color_map = {0: "green", 1: "orange", 2: "red", 3: "darkred"}
    else:
        # Fallback if encoder failed to load
        outcome_labels = {
            0: "Class 0 (Unknown Risk)", 1: "Class 1 (Unknown Risk)",
            2: "Class 2 (Unknown Risk)", 3: "Class 3 (Unknown Risk)"
        }
        color_map = {0: "gray", 1: "gray", 2: "gray", 3: "gray"}

    return model, outcome_labels, color_map

model, OUTCOME_LABELS, COLOR_MAP = load_assets()

# The model's feature names (in the order expected by the model)
FEATURE_NAMES = [
    'Days_Since_Inspection', 'Total_Safety_Complaints', 'Accident_Type_Code',
    'Violations', 'Safety_Score', 'Control_Metric', 'Turbulence_In_gforces',
    'Cabin_Temperature', 'Max_Elevation', 'Adverse_Weather_Metric'
]

# --- 2. Feature Importance Extraction ---

def get_feature_importance():
    """Extracts and formats feature importance from the XGBoost model."""
    if model and hasattr(model, 'best_estimator_'):
        # Correctly access the XGBClassifier step within the Pipeline of the best_estimator_
        xgb_estimator = model.best_estimator_.named_steps['XGB']
        
        if hasattr(xgb_estimator, 'feature_importances_'):
            importances = xgb_estimator.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': FEATURE_NAMES,
                'Importance': importances
            }).sort_values(by='Importance', ascending=True)
            return feature_importance_df
    return None

# --- 3. Input Component Setup ---

def setup_sidebar_inputs():
    """Sets up the input controls in the Streamlit sidebar."""
    st.sidebar.header("Flight Incident Feature Input")
    st.sidebar.markdown("Adjust parameters to simulate different flight and maintenance conditions.")
    
    # Group 1: Integer Inputs (Counts/Categorical Codes)
    days_since_inspection = st.sidebar.slider(
        'Days Since Last Inspection (0-365)',
        min_value=0, max_value=365, value=100, step=1
    )
    total_safety_complaints = st.sidebar.slider(
        'Total Safety Complaints (Count)',
        min_value=0, max_value=50, value=5, step=1
    )
    # Assuming Accident_Type_Code maps to categories in the loaded LabelEncoder
    accident_type_options = [1, 2, 3, 4] # Keep as int for now based on model data type
    accident_type_code = st.sidebar.selectbox(
        'Accident Type Code (Categorical)',
        options=accident_type_options, index=0,
        help="Categorical code for the type of accident scenario."
    )
    violations = st.sidebar.slider(
        'Violations (Count)',
        min_value=0, max_value=20, value=2, step=1
    )
    
    st.sidebar.markdown("---")

    # Group 2: Float Inputs (Scores/Metrics)
    safety_score = st.sidebar.slider(
        'Safety Score (0.0 to 100.0)',
        min_value=0.0, max_value=100.0, value=85.0, step=0.1, format="%.1f"
    )
    control_metric = st.sidebar.slider(
        'Control Metric (0.0 to 1.0)',
        min_value=0.0, max_value=1.0, value=0.5, step=0.01, format="%.2f"
    )
    turbulence_in_gforces = st.sidebar.slider(
        'Turbulence In G-Forces (-2.0 to 2.0)',
        min_value=-2.0, max_value=2.0, value=0.15, step=0.01, format="%.2f"
    )
    cabin_temperature = st.sidebar.slider(
        'Cabin Temperature (°C) (15.0 to 30.0)',
        min_value=15.0, max_value=30.0, value=22.5, step=0.1, format="%.1f"
    )
    max_elevation = st.sidebar.slider(
        'Max Elevation (meters)',
        min_value=1000, max_value=15000, value=10000, step=100
    )
    adverse_weather_metric = st.sidebar.slider(
        'Adverse Weather Metric (0.0 to 1.0)',
        min_value=0.0, max_value=1.0, value=0.75, step=0.01, format="%.2f"
    )

    # Compile inputs into a dictionary
    data = {
        'Days_Since_Inspection': days_since_inspection,
        'Total_Safety_Complaints': total_safety_complaints,
        'Accident_Type_Code': accident_type_code,
        'Violations': violations,
        'Safety_Score': safety_score,
        'Control_Metric': control_metric,
        'Turbulence_In_gforces': turbulence_in_gforces,
        'Cabin_Temperature': cabin_temperature,
        'Max_Elevation': max_elevation,
        'Adverse_Weather_Metric': adverse_weather_metric
    }
    return data

# --- 4. Prediction Logic ---

def make_prediction(input_data):
    """Prepares data, runs prediction, and returns the result/probabilities."""
    if model is None:
        return None, None

    # Convert dictionary input to DataFrame in the correct feature order
    input_df = pd.DataFrame([input_data], columns=FEATURE_NAMES, dtype=np.float32)

    try:
        # Prediction (returns the class index)
        prediction_index = model.predict(input_df)[0]
        predicted_class = OUTCOME_LABELS.get(prediction_index, f"Unknown Index {prediction_index}")

        # Prediction probabilities (for all classes)
        probabilities = model.predict_proba(input_df)[0]

        return predicted_class, probabilities

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        return None, None

# --- 5. Main Application Layout ---

def main():
    st.set_page_config(page_title="Flight Incident Risk Predictor", layout="wide")

    st.title("✈️ Flight Incident Risk Predictor (XGBoost Model)")
    st.markdown(
        """
        Input flight parameters using the sidebar controls. The model predicts the **Risk Severity**
        from four possible outcomes. The color of the predicted result reflects the level of risk.
        """
    )
    # Trigger diagram for context
    st.markdown("")

    if model is None:
        return # Stop execution if model failed to load

    # Get user input data from the sidebar
    input_data = setup_sidebar_inputs()

    # Create a prediction button in the main area
    if st.button('Predict Flight Risk Category', type="primary"):
        predicted_class, probabilities = make_prediction(input_data)

        if predicted_class:
            st.subheader("Prediction Result & Confidence")
            
            # Find the predicted index for coloring
            try:
                # Find the key (index) corresponding to the predicted class value
                pred_index = next(idx for idx, label in OUTCOME_LABELS.items() if label == predicted_class)
                alert_color = COLOR_MAP.get(pred_index, "gray")
                alert_emoji = "🚨" if pred_index >= 2 else "✅"
            except StopIteration:
                 # Fallback if the predicted class label isn't found in the map (shouldn't happen)
                alert_color = "gray"
                alert_emoji = "❓"

            st.markdown(f"### <span style='color:{alert_color};'>{alert_emoji} Predicted Risk Severity: {predicted_class}</span>", unsafe_allow_html=True)

            # Display probabilities as a plot
            st.subheader("Confidence Score by Risk Class")
            prob_df = pd.DataFrame({
                'Risk Class': list(OUTCOME_LABELS.values()),
                'Probability': probabilities
            })
            
            # Highlight the predicted class row in the dataframe
            def highlight_max_prob(s):
                is_max = s == s.max()
                # Use a color that contrasts well with red/darkred for high risk predictions
                return ['background-color: #d1ffc9' if v else '' for v in is_max] # Light green highlight

            # DataFrame width argument is correct
            st.dataframe(
                prob_df.style.apply(highlight_max_prob, subset=['Probability']),
                width='stretch',
                hide_index=True
            )
            
            # Use Plotly for a better looking bar chart
            # We map colors manually for better control over the risk visualization
            color_mapping = {OUTCOME_LABELS[i]: COLOR_MAP[i] for i in sorted(OUTCOME_LABELS.keys())}
            
            fig = px.bar(
                prob_df, 
                x='Risk Class', 
                y='Probability', 
                color='Risk Class',
                color_discrete_map=color_mapping,
                template='plotly_white',
                labels={'Probability': 'Prediction Probability'}
            )
            fig.update_layout(showlegend=False, yaxis_title="Probability")
            
            # **FIX:** Reverting to use_container_width=True for Plotly charts
            # Removed the problematic st.get_option check and associated config logic
            st.plotly_chart(
                fig, 
                use_container_width=True # Reverted to deprecated but functional parameter
            )

            # Optional: Display Input Data
            with st.expander("Review Input Features"):
                st.json(input_data)
    
    st.markdown("---")
    
    # --- Feature Importance Section ---
    importance_df = get_feature_importance()
    if importance_df is not None:
        st.subheader("Feature Importance (Model Insight)")
        st.markdown("This chart indicates which features had the **greatest impact** on the model's predictions.")
        
        # Create Plotly Feature Importance Plot
        fig_imp = px.bar(
            importance_df, 
            x='Importance', 
            y='Feature', 
            orientation='h', 
            template='plotly_white',
            title='Feature Importance for Risk Prediction'
        )
        fig_imp.update_layout(
            yaxis={'categoryorder':'total ascending'},
            xaxis_title="Importance Score (Gain)"
        )
        # **FIX:** Reverting to use_container_width=True for Plotly charts
        st.plotly_chart(
            fig_imp, 
            use_container_width=True # Reverted to deprecated but functional parameter
        )
        # Trigger another diagram for specific, actionable insight
        st.markdown("")


# --- 6. Run the Application ---
if __name__ == "__main__":
    main()

