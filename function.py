# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
from pathlib import Path

# --- Third-Party Libraries ---
import joblib
import lime.lime_tabular
import numpy as np
import pandas as pd

# --- Web Dashboard Framework ---
import streamlit as st


# ==============================================================================
# 1. MODEL LOADING
# ==============================================================================
# Resolve model directory relative to this file, with fallback to parent directory
_HERE = Path(__file__).resolve().parent
MODEL_DIR = (
    _HERE / "2-Label-Maternal-Health-Risk-Model"
    if (_HERE / "2-Label-Maternal-Health-Risk-Model").exists()
    else _HERE.parent / "2-Label-Maternal-Health-Risk-Model"
)


@st.cache_resource
def load_models():
    """
    Loads the trained machine learning model and LIME background data into memory.
    Uses @st.cache_resource so these heavy files are loaded only once during
    server startup, preventing redundant memory resets on every UI interaction.
    """
    try:
        best_model = joblib.load(MODEL_DIR / "best_model_final.joblib")
        lime_training_data = np.load(MODEL_DIR / "lime_training_data.npy")

        return best_model, lime_training_data

    # ---------------------------------------------------------
    # EXCEPTION HANDLING & ERROR ROUTING (STREAMLIT LEVEL)
    # ---------------------------------------------------------
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e).lower()
        error_raw = str(e)

        st.error("💥 **[CRITICAL FAILURE]** Process aborted during Model Initialization!")

        # 1. Handling Missing Files/Features
        if error_type == "FileNotFoundError" or "file" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Missing required model file. Details: `{error_raw}`")
            st.stop()

        # 2. Handling Data Type Mismatches
        elif error_type == "TypeError" or "type" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Incompatible data type encountered during loading. Details: `{error_raw}`")
            st.stop()

        # 3. Handling Value/Shape Mismatch
        elif error_type == "ValueError" or "value" in error_msg or "shape" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Array shape or value mismatch in model files. Details: `{error_raw}`")
            st.stop()

        # 4. Handling Corrupted Model Objects
        elif error_type == "AttributeError" or "attribute" in error_msg or "EOFError" in error_type:
            st.error(f"🚨 **[SYSTEM ERROR] {error_type}:** Model object is corrupted or missing attributes. Details: `{error_raw}`")
            st.stop()

        # 5. Handling Unfitted Models
        elif error_type == "NotFittedError" or "fitted" in error_msg:
            st.error(f"🚨 **[MODEL ERROR] {error_type}:** Attempting to load an untrained model. Details: `{error_raw}`")
            st.stop()

        # 6. Fallback for any other unknown errors
        else:
            st.error(f"🚨 **[UNKNOWN ERROR] {error_type}:** Unexpected failure during execution. Details: `{error_raw}`")
            st.stop()


best_model, lime_training_data = load_models()


# ==============================================================================
# 2. GLOBAL CONFIGURATION
# ==============================================================================
RANDOM_SEED = 42
TARGET_LABELS = ["low risk", "elevated risk"]
num_columns = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
cat_columns = ["RiskLevel"]


# ==============================================================================
# 3. DATA PREPARATION FUNCTIONS (FEATURE ENGINEERING)
# ==============================================================================
def prepare_data(
    age: int,
    systolic_bp: int,
    diastolic_bp: int,
    blood_glucose: float,
    body_temp: float,
    heart_rate: int,
) -> pd.DataFrame:
    """
    Transforms raw patient health input parameters into a structured Pandas DataFrame.
    Prepares the data exactly as required by the preprocessing pipeline.
    """
    try:
        # Pandas requires scalar values to be wrapped in iterables (like lists)
        # to construct a DataFrame successfully when an explicit index is not provided.
        df_testing = pd.DataFrame({
            "Age": [age],
            "SystolicBP": [systolic_bp],
            "DiastolicBP": [diastolic_bp],
            "BS": [blood_glucose],
            "BodyTemp": [body_temp],
            "HeartRate": [heart_rate],
        })

        return df_testing

    # ---------------------------------------------------------
    # EXCEPTION HANDLING & ERROR ROUTING (STREAMLIT LEVEL)
    # ---------------------------------------------------------
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e).lower()
        error_raw = str(e)

        st.error("💥 **[CRITICAL FAILURE]** Process aborted during Data Preparation!")

        # 1. Handling Missing Columns/Features
        if error_type == "KeyError" or "key" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Missing required feature/column. Details: `{error_raw}`")
            st.stop()

        # 2. Handling Data Type Mismatches
        elif error_type == "TypeError" or "type" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Incompatible data type encountered. Details: `{error_raw}`")
            st.stop()

        # 3. Handling Value/Shape Mismatch
        elif error_type == "ValueError" or "value" in error_msg or "shape" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Input data shape or value mismatch. Details: `{error_raw}`")
            st.stop()

        # 4. Handling Corrupted Model Objects
        elif error_type == "AttributeError" or "attribute" in error_msg:
            st.error(f"🚨 **[SYSTEM ERROR] {error_type}:** Data object is corrupted. Details: `{error_raw}`")
            st.stop()

        # 5. Handling Unfitted Models / State
        elif error_type == "NotFittedError" or "fitted" in error_msg:
            st.error(f"🚨 **[MODEL ERROR] {error_type}:** Attempting to process with an untrained state. Details: `{error_raw}`")
            st.stop()

        # 6. Fallback for any other unknown errors
        else:
            st.error(f"🚨 **[UNKNOWN ERROR] {error_type}:** Unexpected failure during execution. Details: `{error_raw}`")
            st.stop()


# ==============================================================================
# 4. INFERENCE FUNCTION (PREDICTION)
# ==============================================================================
def predict(
    df_testing: pd.DataFrame,
    best_model=best_model,
    target_labels: list = TARGET_LABELS,
) -> tuple:
    """
    Executes model inference on the prepared DataFrame.
    Extracts the predicted class label, overall confidence, and exact probabilities for both
    binary risk levels (low risk / elevated risk).
    """
    try:
        # Generate predictions and probabilities using the loaded model
        y_pred = best_model.predict(df_testing)
        y_pred_proba = best_model.predict_proba(df_testing)

        # Bulletproof flattening: some estimators return 1D prediction arrays while others
        # return 2D arrays, so flattening ensures a consistent, single-value extraction below.
        y_pred_flat = np.array(y_pred).flatten()

        # Extract specific values for the single patient instance (index 0)
        pred_index = int(y_pred_flat[0])
        prediction = target_labels[pred_index]

        # Extract the highest probability (confidence score) and format it as a percentage string (e.g., "95.5%")
        prediction_conf = ((y_pred_proba.max(axis=1) * 100).round(2).astype(str) + "%")[0]

        # Extract the raw floating-point probabilities for each specific risk level class for granular UI display
        low_risk_score = y_pred_proba[:, 0].astype(float)[0]
        elevated_risk_score = y_pred_proba[:, 1].astype(float)[0]

        return prediction, prediction_conf, low_risk_score, elevated_risk_score

    # ---------------------------------------------------------
    # EXCEPTION HANDLING & ERROR ROUTING (STREAMLIT LEVEL)
    # ---------------------------------------------------------
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e).lower()
        error_raw = str(e)

        st.error("💥 **[CRITICAL FAILURE]** Process aborted during Model Prediction!")

        # 1. Handling Missing Columns/Features
        if error_type == "KeyError" or "key" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** A required data field is missing from the processing pipeline. Details: `{error_raw}`")
            st.stop()

        # 2. Handling Data Type Mismatches
        elif error_type == "TypeError" or "type" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Incorrect data type passed to the processing function. Details: `{error_raw}`")
            st.stop()

        # 3. Handling Value/Shape Mismatch
        elif error_type == "ValueError" or "value" in error_msg or "shape" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** The input data shape or value does not match the model's requirements. Details: `{error_raw}`")
            st.stop()

        # 4. Handling Corrupted Model Objects
        elif error_type == "AttributeError" or "attribute" in error_msg:
            st.error(f"🚨 **[SYSTEM ERROR] {error_type}:** Internal model architecture error during prediction (corrupted object). Details: `{error_raw}`")
            st.stop()

        # 5. Handling Unfitted Models
        elif error_type == "NotFittedError" or "fitted" in error_msg:
            st.error(f"🚨 **[MODEL ERROR] {error_type}:** The loaded machine learning model is not trained. Details: `{error_raw}`")
            st.stop()

        # 6. Fallback for any other unknown errors
        else:
            st.error(f"🚨 **[UNKNOWN ERROR] {error_type}:** An unexpected error occurred during prediction. Details: `{error_raw}`")
            st.stop()


# ==============================================================================
# 5. EXPLAINABILITY FUNCTION (LIME)
# ==============================================================================
def explain(
    df_testing: pd.DataFrame,
    best_model=best_model,
    X_train_processed: np.ndarray = lime_training_data,
    target_labels: list = TARGET_LABELS,
    random_seed: int = RANDOM_SEED,
) -> tuple:
    """
    Generates LIME (Local Interpretable Model-agnostic Explanations) outputs: HTML, Matplotlib figure, and feature weights.
    Inverse-transforms the Yeo-Johnson background data so explanations are displayed in original units.
    """
    try:
        # Isolate the preprocessing step and model from the pipeline
        # to process background data and predictions separately for LIME compatibility.
        preprocessor = best_model.named_steps["Preprocessing"]
        ml_model = best_model.named_steps["Model"]

        # The background data is stored Yeo-Johnson transformed, so convert it back to original units
        scaler = preprocessor.named_transformers_["yeo_johnson"]
        background = scaler.inverse_transform(X_train_processed)

        # Extract original feature names from the preprocessor
        preprocessor.verbose_feature_names_out = False
        features = preprocessor.get_feature_names_out()

        # Initialize the Tabular Explainer with the background data in original units
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=background,
            feature_names=features,
            class_names=target_labels,
            mode="classification",
            random_state=random_seed,
        )

        # LIME creates variations in original units, so transform them before the model sees them
        def predict_original(rows):
            # LIME fills constant bins with 0, so replace it with the real minimum value
            rows = np.where(rows == 0, background.min(axis=0), rows)
            frame = pd.DataFrame(rows, columns=list(features))
            return ml_model.predict_proba(preprocessor.transform(frame))

        # Explain the single patient using the original input values (always wrt Elevated Risk, label 1)
        explanation = explainer.explain_instance(
            data_row=df_testing.iloc[0].to_numpy(dtype=float),
            predict_fn=predict_original,
            num_features=10,
            labels=(1,),
        )

        # Matplotlib figure object from the LIME explanation
        fig = explanation.as_pyplot_figure()
        fig.suptitle("LIME Local Explanation", fontsize=14, fontweight="bold", y=1.05)

        # Primary axes object of the figure
        ax = fig.axes[0]

        # Numerical text annotations for the bar containers
        for container in ax.containers:
            ax.bar_label(container, fmt="%+.3f", padding=3)

        # X-axis boundary limits and horizontal margin metrics
        xmin, xmax = ax.get_xlim()
        pad = (xmax - xmin) * 0.15
        ax.set_xlim(xmin - pad, xmax + pad)

        # Extract explanation formats for UI rendering (HTML, static plot, and raw weights)
        html_data = explanation.as_html()
        explanation_figure = fig
        feature_weights = explanation.as_list()

        return html_data, explanation_figure, feature_weights

    # ---------------------------------------------------------
    # EXCEPTION HANDLING & ERROR ROUTING (STREAMLIT LEVEL)
    # ---------------------------------------------------------
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e).lower()
        error_raw = str(e)

        st.error("💥 **[CRITICAL FAILURE]** Process aborted during LIME explanation!")

        # 1. Handling Missing Columns/Features
        if error_type == "KeyError" or "key" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** A required data field is missing from the processing pipeline. Details: `{error_raw}`")
            st.stop()

        # 2. Handling Data Type Mismatches
        elif error_type == "TypeError" or "type" in error_msg:
            st.error(f"🚨 **[DATA ERROR] {error_type}:** Incorrect data type passed to the processing function. Details: `{error_raw}`")
            st.stop()

        # 3. Handling LIME Data Mismatch (Crucial for Explainable AI)
        elif error_type == "ValueError" or "value" in error_msg or "shape" in error_msg:
            st.error(f"🚨 **[LIME ERROR] {error_type}:** The input data shape does not match the LIME background dataset. Details: `{error_raw}`")
            st.stop()

        # 4. Handling Corrupted Model/Explainer Objects
        elif error_type == "AttributeError" or "attribute" in error_msg:
            st.error(f"🚨 **[SYSTEM ERROR] {error_type}:** Internal model architecture error during explanation generation. Details: `{error_raw}`")
            st.stop()

        # 5. Handling Unfitted Models
        elif error_type == "NotFittedError" or "fitted" in error_msg:
            st.error(f"🚨 **[MODEL ERROR] {error_type}:** The loaded machine learning model is not trained. Details: `{error_raw}`")
            st.stop()

        # 6. Fallback for any other unknown errors
        else:
            st.error(f"🚨 **[UNKNOWN ERROR] {error_type}:** An unexpected server error occurred during LIME generation. Details: `{error_raw}`")
            st.stop()
