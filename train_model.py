# train_model.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
try:
    df = pd.read_csv("flood_landslide_dataset.csv")
except FileNotFoundError:
    print("Error: flood_landslide_dataset.csv not found")
    exit(1)
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit(1)

# -----------------------------
# 2️⃣ Create Target Columns Safely
# -----------------------------
# Flood Risk
if "Flood_Risk" not in df.columns:
    flood_conditions = []
    if "Rainfall_mm" in df.columns:
        flood_conditions.append(df["Rainfall_mm"] > 300)
    if "Soil_Moisture" in df.columns:
        flood_conditions.append(df["Soil_Moisture"] > 0.7)
    if "River_Distance_km" in df.columns:
        flood_conditions.append(df["River_Distance_km"] < 3)
    if flood_conditions:
        df["Flood_Risk"] = pd.concat(flood_conditions, axis=1).any(axis=1).astype(int)
    else:
        df["Flood_Risk"] = 0

# Landslide Risk
if "Landslide_Risk" not in df.columns:
    landslide_conditions = []
    if "Slope_Degree" in df.columns:
        landslide_conditions.append(df["Slope_Degree"] > 20)
    if "Rainfall_mm" in df.columns:
        landslide_conditions.append(df["Rainfall_mm"] > 350)
    if "Soil_Type" in df.columns:
        landslide_conditions.append(df["Soil_Type"] == "Clay")
    if landslide_conditions:
        df["Landslide_Risk"] = pd.concat(landslide_conditions, axis=1).any(axis=1).astype(int)
    else:
        df["Landslide_Risk"] = 0

# -----------------------------
# 3️⃣ Encode Categorical Features
# -----------------------------
categorical_cols = []
encoders = {}

for col in df.select_dtypes(include="object").columns:
    try:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        joblib.dump(le, f"{col}_encoder.pkl")
        categorical_cols.append(col)
    except Exception as e:
        print(f"Error encoding column {col}: {e}")

# -----------------------------
# 4️⃣ Scale Features and Save Feature List
# -----------------------------
features = df.drop(["Flood_Risk", "Landslide_Risk"], axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
joblib.dump(scaler, "scaler.pkl")

# Save feature columns for prediction
feature_columns = features.columns.tolist()
joblib.dump(feature_columns, "feature_columns.pkl")

# -----------------------------
# 5️⃣ Train Models
# -----------------------------
# Flood Risk Models
flood_rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_scaled, df["Flood_Risk"])
flood_lr = LogisticRegression(max_iter=1000).fit(X_scaled, df["Flood_Risk"])
flood_svm = SVC(probability=True).fit(X_scaled, df["Flood_Risk"])

# Landslide Risk Models
landslide_rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_scaled, df["Landslide_Risk"])
landslide_lr = LogisticRegression(max_iter=1000).fit(X_scaled, df["Landslide_Risk"])
landslide_svm = SVC(probability=True).fit(X_scaled, df["Landslide_Risk"])

# -----------------------------
# 6️⃣ Save Models
# -----------------------------
joblib.dump(flood_rf, "flood_RandomForest.pkl")
joblib.dump(flood_lr, "flood_LogisticRegression.pkl")
joblib.dump(flood_svm, "flood_SVM.pkl")

joblib.dump(landslide_rf, "landslide_RandomForest.pkl")
joblib.dump(landslide_lr, "landslide_LogisticRegression.pkl")
joblib.dump(landslide_svm, "landslide_SVM.pkl")

print("✅ Dataset loaded, models, encoders, scaler, and feature list are ready!")
