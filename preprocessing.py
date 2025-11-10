import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

class DataPreprocessor:
    def __init__(self):
        self.encoders = {}
        self.scaler = StandardScaler()
        self.smote = SMOTE(random_state=42)
        self.feature_columns = None
    
    def create_synthetic_dataset(self, n_rows=1000):
        """Create synthetic dataset for training"""
        np.random.seed(42)
        
        data = {
            "Rainfall_mm": np.random.randint(50, 500, n_rows),
            "Temperature_C": np.random.randint(10, 40, n_rows),
            "Humidity_%": np.random.randint(30, 100, n_rows),
            "Soil_Moisture": np.random.uniform(0.1, 1.0, n_rows),
            "Soil_Type": np.random.choice(["Clay", "Sandy", "Loamy"], n_rows),
            "Slope_Degree": np.random.randint(0, 60, n_rows),
            "Elevation_m": np.random.randint(50, 3000, n_rows),
            "River_Distance_km": np.random.uniform(0.1, 50.0, n_rows),
            "Vegetation_Index": np.random.uniform(0, 1, n_rows),
            "Population_Density": np.random.randint(50, 10000, n_rows),
            "Land_Use": np.random.choice(["Urban", "Agriculture", "Forest"], n_rows),
            "Previous_Floods": np.random.randint(0, 5, n_rows),
            "Previous_Landslides": np.random.randint(0, 5, n_rows),
        }
        
        # Create target variables
        data["Flood_Risk"] = np.where(
            (data["Rainfall_mm"] > 300) & (data["River_Distance_km"] < 5) & (data["Soil_Moisture"] > 0.7),
            1, 0
        )
        data["Landslide_Risk"] = np.where(
            (data["Slope_Degree"] > 30) & (data["Rainfall_mm"] > 250) & (data["Previous_Landslides"] > 1),
            1, 0
        )
        
        return pd.DataFrame(data)
    
    def encode_categorical_features(self, df):
        """Encode categorical features to numerical values"""
        categorical_cols = ["Soil_Type", "Land_Use"]
        
        for col in categorical_cols:
            if col in df.columns:
                self.encoders[col] = LabelEncoder()
                df[col] = self.encoders[col].fit_transform(df[col])
        
        return df
    
    def scale_features(self, X):
        """Scale numerical features"""
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled
    
    def balance_dataset(self, X, y):
        """Balance dataset using SMOTE"""
        X_balanced, y_balanced = self.smote.fit_resample(X, y)
        return X_balanced, y_balanced
    
    def preprocess_training_data(self, df):
        """Complete preprocessing pipeline for training data"""
        # Encode categorical features
        df_processed = self.encode_categorical_features(df.copy())
        
        # Separate features and targets
        X = df_processed.drop(["Flood_Risk", "Landslide_Risk"], axis=1)
        y_flood = df_processed["Flood_Risk"]
        y_landslide = df_processed["Landslide_Risk"]
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scale_features(X)
        
        # Balance datasets
        X_flood_balanced, y_flood_balanced = self.balance_dataset(X_scaled, y_flood)
        X_landslide_balanced, y_landslide_balanced = self.balance_dataset(X_scaled, y_landslide)
        
        return (X_flood_balanced, y_flood_balanced, 
                X_landslide_balanced, y_landslide_balanced, X_scaled)
    
    def preprocess_prediction_data(self, data_dict):
        """Preprocess new data for prediction"""
        # Create DataFrame from input dictionary
        df = pd.DataFrame([data_dict])
        
        # Encode categorical features using fitted encoders
        for col, encoder in self.encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col])
        
        # Ensure correct feature order
        if self.feature_columns:
            df = df[self.feature_columns]
        
        # Scale features using fitted scaler
        X_scaled = self.scaler.transform(df)
        
        return X_scaled
    
    def save_preprocessors(self, filepath_prefix=""):
        """Save all preprocessing components"""
        # Save encoders
        for col, encoder in self.encoders.items():
            joblib.dump(encoder, f"{filepath_prefix}{col}_encoder.pkl")
        
        # Save scaler
        joblib.dump(self.scaler, f"{filepath_prefix}scaler.pkl")
        
        # Save feature columns
        joblib.dump(self.feature_columns, f"{filepath_prefix}feature_columns.pkl")
        
        print("✅ Preprocessing components saved successfully!")
    
    def load_preprocessors(self, filepath_prefix=""):
        """Load all preprocessing components"""
        try:
            # Load encoders
            for col in ["Soil_Type", "Land_Use"]:
                try:
                    self.encoders[col] = joblib.load(f"{filepath_prefix}{col}_encoder.pkl")
                except FileNotFoundError:
                    print(f"Warning: {col}_encoder.pkl not found")
            
            # Load scaler
            self.scaler = joblib.load(f"{filepath_prefix}scaler.pkl")
            
            # Load feature columns
            self.feature_columns = joblib.load(f"{filepath_prefix}feature_columns.pkl")
            
            print("✅ Preprocessing components loaded successfully!")
            return True
            
        except FileNotFoundError as e:
            print(f"❌ Error loading preprocessing components: {e}")
            return False
    
    def validate_input_data(self, data_dict):
        """Validate input data ranges and types"""
        validations = {
            'Rainfall_mm': (50, 500),
            'Temperature_C': (10, 40),
            'Humidity_%': (30, 100),
            'Soil_Moisture': (0.1, 1.0),
            'Slope_Degree': (0, 60),
            'Elevation_m': (50, 3000),
            'River_Distance_km': (0.1, 50.0),
            'Vegetation_Index': (0, 1),
            'Population_Density': (50, 10000),
            'Previous_Floods': (0, 5),
            'Previous_Landslides': (0, 5)
        }
        
        categorical_values = {
            'Soil_Type': ['Clay', 'Sandy', 'Loamy'],
            'Land_Use': ['Urban', 'Agriculture', 'Forest']
        }
        
        # Validate numerical ranges
        for field, (min_val, max_val) in validations.items():
            if field in data_dict:
                value = data_dict[field]
                if not (min_val <= value <= max_val):
                    raise ValueError(f"{field} must be between {min_val} and {max_val}")
        
        # Validate categorical values
        for field, valid_values in categorical_values.items():
            if field in data_dict:
                if data_dict[field] not in valid_values:
                    raise ValueError(f"{field} must be one of {valid_values}")
        
        return True

# Utility function for easy import
def get_preprocessor():
    """Get a new DataPreprocessor instance"""
    return DataPreprocessor()