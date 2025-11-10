
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from preprocessing import DataPreprocessor

# 1. Initialize Preprocessor and Create Dataset
preprocessor = DataPreprocessor()
df = preprocessor.create_synthetic_dataset(1000)
print("Sample dataset:\n", df.head())

# 2. Preprocessing
X_flood_res, y_flood_res, X_land_res, y_land_res, X_scaled = preprocessor.preprocess_training_data(df)

# Train-Test Split
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_flood_res, y_flood_res, test_size=0.2, random_state=42)
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X_land_res, y_land_res, test_size=0.2, random_state=42)

# 4. Train ML Models

# Flood Risk Model
flood_model = RandomForestClassifier(n_estimators=100, random_state=42)
flood_model.fit(X_train_f, y_train_f)
flood_preds = flood_model.predict(X_test_f)
# Landslide Risk Model
landslide_model = LogisticRegression(max_iter=500)
landslide_model.fit(X_train_l, y_train_l)
landslide_preds = landslide_model.predict(X_test_l)
# 5. Evaluation
print("\n--- Flood Risk Model ---")
print("Accuracy:", accuracy_score(y_test_f, flood_preds))
print(classification_report(y_test_f, flood_preds))

print("\n--- Landslide Risk Model ---")
print("Accuracy:", accuracy_score(y_test_l, landslide_preds))
print(classification_report(y_test_l, landslide_preds))
# 6. Prediction for New Data
new_data_dict = {
    "Rainfall_mm": 400,
    "Temperature_C": 28,
    "Humidity_%": 85,
    "Soil_Moisture": 0.9,
    "Soil_Type": "Clay",
    "Slope_Degree": 35,
    "Elevation_m": 500,
    "River_Distance_km": 2.0,
    "Vegetation_Index": 0.5,
    "Population_Density": 2000,
    "Land_Use": "Urban",
    "Previous_Floods": 2,
    "Previous_Landslides": 2
}

new_data_scaled = preprocessor.preprocess_prediction_data(new_data_dict)

flood_prediction = flood_model.predict(new_data_scaled)
landslide_prediction = landslide_model.predict(new_data_scaled)

print("\n--- New Sample Prediction ---")
print("Flood Risk:", "High" if flood_prediction[0] == 1 else "Low")
print("Landslide Risk:", "High" if landslide_prediction[0] == 1 else "Low")
# --------------------------------------------
# 6. Console-based User Input & Prediction
# --------------------------------------------
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Use the preprocessor for input validation and processing

def get_user_input():
    print("\nEnter details to predict Flood and Landslide Risk:\n")
    try:
        data = {
            "Rainfall_mm": float(input("Rainfall (mm): ")),
            "Temperature_C": float(input("Temperature (°C): ")),
            "Humidity_%": float(input("Humidity (%): ")),
            "Soil_Moisture": float(input("Soil Moisture (0 to 1): ")),
            "Soil_Type": input("Soil Type (Clay/Sandy/Loamy): "),
            "Slope_Degree": float(input("Slope (degrees): ")),
            "Elevation_m": float(input("Elevation (m): ")),
            "River_Distance_km": float(input("Distance to River (km): ")),
            "Vegetation_Index": float(input("Vegetation Index (0 to 1): ")),
            "Population_Density": float(input("Population Density: ")),
            "Land_Use": input("Land Use (Urban/Agriculture/Forest): "),
            "Previous_Floods": int(input("Previous Floods (count): ")),
            "Previous_Landslides": int(input("Previous Landslides (count): "))
        }
        return pd.DataFrame([data])
    except ValueError as e:
        print(f"Error: Invalid input format - {e}")
        return None

# Get input from user
user_data = get_user_input()

if user_data is not None:
    try:
        # Convert DataFrame to dictionary
        user_dict = user_data.iloc[0].to_dict()
        
        # Preprocess using the preprocessor
        user_data_scaled = preprocessor.preprocess_prediction_data(user_dict)
        
        # Make predictions
        flood_pred = flood_model.predict(user_data_scaled)
        landslide_pred = landslide_model.predict(user_data_scaled)
        
        print("\n--- Prediction Results ---")
        print("Flood Risk:", "High" if flood_pred[0] == 1 else "Low")
        print("Landslide Risk:", "High" if landslide_pred[0] == 1 else "Low")
    except Exception as e:
        print(f"Error during prediction: {e}")
else:
    print("Failed to get valid input data.")
