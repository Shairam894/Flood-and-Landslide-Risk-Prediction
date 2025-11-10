# predict_risk.py
import pandas as pd
import joblib
from statistics import mode
from preprocessing import DataPreprocessor

# -----------------------------
# 1️⃣ Load Preprocessor and Models
# -----------------------------
preprocessor = DataPreprocessor()

# Load preprocessing components
if not preprocessor.load_preprocessors():
    print("❌ Failed to load preprocessing components")
    exit(1)

# Load models
try:
    flood_models = [
        joblib.load("flood_RandomForest.pkl"),
        joblib.load("flood_LogisticRegression.pkl"),
        joblib.load("flood_SVM.pkl")
    ]
    
    landslide_models = [
        joblib.load("landslide_RandomForest.pkl"),
        joblib.load("landslide_LogisticRegression.pkl"),
        joblib.load("landslide_SVM.pkl")
    ]
except FileNotFoundError as e:
    print(f"❌ Error: Model file not found - {e}")
    exit(1)

# -----------------------------
# 2️⃣ Get User Input with Validation
# -----------------------------
def get_numeric_input(prompt, min_val=None, max_val=None):
    while True:
        try:
            value = float(input(prompt))
            if min_val is not None and value < min_val:
                print(f"❌ Value must be >= {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"❌ Value must be <= {max_val}")
                continue
            return value
        except ValueError:
            print("❌ Please enter a valid number.")

def get_categorical_input(prompt, valid_options):
    while True:
        val = input(prompt).strip()
        if val in valid_options:
            return val
        print(f"❌ Invalid input. Choose from {valid_options}.")

# Get user input
user_input = {
    "Rainfall_mm": get_numeric_input("Rainfall (mm): ", 50, 500),
    "Temperature_C": get_numeric_input("Temperature (°C): ", 10, 40),
    "Humidity_%": get_numeric_input("Humidity (%): ", 30, 100),
    "Soil_Moisture": get_numeric_input("Soil Moisture (0-1): ", 0.1, 1.0),
    "Slope_Degree": get_numeric_input("Slope (degrees): ", 0, 60),
    "Elevation_m": get_numeric_input("Elevation (m): ", 50, 3000),
    "River_Distance_km": get_numeric_input("Distance to River (km): ", 0.1, 50.0),
    "Vegetation_Index": get_numeric_input("Vegetation Index (0-1): ", 0, 1),
    "Population_Density": get_numeric_input("Population Density: ", 50, 10000),
    "Previous_Floods": int(get_numeric_input("Previous Floods (count): ", 0, 5)),
    "Previous_Landslides": int(get_numeric_input("Previous Landslides (count): ", 0, 5)),
    "Soil_Type": get_categorical_input("Soil Type (Clay/Sandy/Loamy): ", ["Clay", "Sandy", "Loamy"]),
    "Land_Use": get_categorical_input("Land Use (Urban/Agriculture/Forest): ", ["Urban", "Agriculture", "Forest"])
}

# -----------------------------
# 3️⃣ Preprocess and Make Predictions
# -----------------------------
try:
    # Validate input data
    preprocessor.validate_input_data(user_input)
    
    # Preprocess user input
    user_data_scaled = preprocessor.preprocess_prediction_data(user_input)
    
    # Make predictions
    flood_preds = [model.predict(user_data_scaled)[0] for model in flood_models]
    landslide_preds = [model.predict(user_data_scaled)[0] for model in landslide_models]
    
    final_flood_pred = mode(flood_preds)
    final_landslide_pred = mode(landslide_preds)
except Exception as e:
    print(f"❌ Error during prediction: {e}")
    exit(1)

# -----------------------------
# 5️⃣ Show Results
# -----------------------------
print("\n--- Final Combined Prediction Results ---")
print(f"Flood Risk: {'High' if final_flood_pred == 1 else 'Low'}")
print(f"Landslide Risk: {'High' if final_landslide_pred == 1 else 'Low'}")
print("\n✅ This result is based on Random Forest, Logistic Regression, and SVM combined prediction.")
