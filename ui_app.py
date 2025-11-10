import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

class RiskPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🌊 Flood & Landslide Risk Prediction 🏔️")
        self.root.geometry("800x900")
        self.root.configure(bg='#1e3a8a')
        
        # Configure styles
        self.setup_styles()
        
        # Initialize models
        self.setup_models()
        
        # Create UI
        self.create_widgets()
    
    def setup_styles(self):
        """Configure modern UI styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure styles
        style.configure('Title.TLabel', font=('Arial', 24, 'bold'), foreground='white', background='#1e3a8a')
        style.configure('Subtitle.TLabel', font=('Arial', 12), foreground='#e5e7eb', background='#1e3a8a')
        style.configure('Field.TLabel', font=('Arial', 10, 'bold'), foreground='#374151', background='#f9fafb')
        style.configure('Modern.TEntry', fieldbackground='white', borderwidth=2, relief='solid')
        style.configure('Modern.TCombobox', fieldbackground='white', borderwidth=2, relief='solid')
        style.configure('Predict.TButton', font=('Arial', 14, 'bold'), foreground='white', background='#059669')
        style.configure('Sample.TButton', font=('Arial', 10), foreground='white', background='#3b82f6')
        style.configure('Card.TFrame', background='#f9fafb', relief='raised', borderwidth=2)
    
    def setup_models(self):
        """Initialize and train the models"""
        try:
            # Create synthetic dataset
            np.random.seed(42)
            n_rows = 1000
            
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
            
            # Target variables
            data["Flood_Risk"] = np.where(
                (data["Rainfall_mm"] > 300) & (data["River_Distance_km"] < 5) & (data["Soil_Moisture"] > 0.7),
                1, 0
            )
            data["Landslide_Risk"] = np.where(
                (data["Slope_Degree"] > 30) & (data["Rainfall_mm"] > 250) & (data["Previous_Landslides"] > 1),
                1, 0
            )
            
            df = pd.DataFrame(data)
            
            # Preprocessing
            self.encoders = {}
            categorical_cols = ["Soil_Type", "Land_Use"]
            
            for col in categorical_cols:
                self.encoders[col] = LabelEncoder()
                df[col] = self.encoders[col].fit_transform(df[col])
            
            X = df.drop(["Flood_Risk", "Landslide_Risk"], axis=1)
            y_flood = df["Flood_Risk"]
            y_landslide = df["Landslide_Risk"]
            
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            smote = SMOTE(random_state=42)
            
            X_flood_res, y_flood_res = smote.fit_resample(X_scaled, y_flood)
            X_land_res, y_land_res = smote.fit_resample(X_scaled, y_landslide)
            
            # Train models
            self.flood_model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.flood_model.fit(X_flood_res, y_flood_res)
            
            self.landslide_model = LogisticRegression(max_iter=500)
            self.landslide_model.fit(X_land_res, y_land_res)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize models: {e}")
    
    def create_widgets(self):
        """Create the attractive UI widgets"""
        # Header section
        header_frame = tk.Frame(self.root, bg='#1e3a8a', height=120)
        header_frame.pack(fill='x', padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        # Title with emoji
        title_label = ttk.Label(header_frame, text="🌊 Risk Prediction System 🏔️", 
                               style='Title.TLabel')
        title_label.pack(pady=(20, 5))
        
        subtitle_label = ttk.Label(header_frame, text="Advanced AI-Powered Flood & Landslide Risk Assessment", 
                                  style='Subtitle.TLabel')
        subtitle_label.pack(pady=(0, 20))
        
        # Main container with gradient effect
        main_container = tk.Frame(self.root, bg='#f3f4f6')
        main_container.pack(fill='both', expand=True, padx=0, pady=0)
        
        # Scrollable frame
        canvas = tk.Canvas(main_container, bg='#f3f4f6', highlightthickness=0)
        scrollbar = ttk.Scrollbar(main_container, orient='vertical', command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas, style='Card.TFrame')
        
        scrollable_frame.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=scrollable_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side='left', fill='both', expand=True, padx=20, pady=20)
        scrollbar.pack(side='right', fill='y')
        
        # Input section
        input_frame = ttk.LabelFrame(scrollable_frame, text="📊 Environmental Parameters", 
                                    padding=20, style='Card.TFrame')
        input_frame.pack(fill='x', padx=20, pady=10)
        
        # Input fields with icons
        self.entries = {}
        
        # Numerical inputs with emojis
        numerical_fields = [
            ("🌧️ Rainfall (mm)", "Rainfall_mm", 0, 500),
            ("🌡️ Temperature (°C)", "Temperature_C", 10, 40),
            ("💧 Humidity (%)", "Humidity_%", 30, 100),
            ("🌱 Soil Moisture (0-1)", "Soil_Moisture", 0.1, 1.0),
            ("⛰️ Slope (degrees)", "Slope_Degree", 0, 60),
            ("🏔️ Elevation (m)", "Elevation_m", 50, 3000),
            ("🏞️ Distance to River (km)", "River_Distance_km", 0.1, 50.0),
            ("🌿 Vegetation Index (0-1)", "Vegetation_Index", 0, 1),
            ("🏘️ Population Density", "Population_Density", 50, 10000),
            ("🌊 Previous Floods", "Previous_Floods", 0, 5),
            ("🏔️ Previous Landslides", "Previous_Landslides", 0, 5)
        ]
        
        # Create grid layout
        for i, (label_text, field_name, min_val, max_val) in enumerate(numerical_fields):
            row = i // 2
            col = (i % 2) * 2
            
            ttk.Label(input_frame, text=label_text, style='Field.TLabel').grid(
                row=row, column=col, sticky="w", padx=(10, 5), pady=8)
            entry = ttk.Entry(input_frame, width=15, style='Modern.TEntry', font=('Arial', 10))
            entry.grid(row=row, column=col+1, padx=(5, 20), pady=8, sticky='ew')
            self.entries[field_name] = entry
        
        # Dropdown section
        dropdown_frame = ttk.LabelFrame(scrollable_frame, text="🏞️ Location Characteristics", 
                                       padding=20, style='Card.TFrame')
        dropdown_frame.pack(fill='x', padx=20, pady=10)
        
        # Soil Type
        ttk.Label(dropdown_frame, text="🏔️ Soil Type", style='Field.TLabel').grid(
            row=0, column=0, sticky="w", padx=10, pady=8)
        self.soil_type_var = tk.StringVar()
        soil_combo = ttk.Combobox(dropdown_frame, textvariable=self.soil_type_var, 
                                 values=["Clay", "Sandy", "Loamy"], state="readonly", 
                                 width=15, style='Modern.TCombobox', font=('Arial', 10))
        soil_combo.grid(row=0, column=1, padx=10, pady=8)
        
        # Land Use
        ttk.Label(dropdown_frame, text="🌍 Land Use", style='Field.TLabel').grid(
            row=0, column=2, sticky="w", padx=10, pady=8)
        self.land_use_var = tk.StringVar()
        land_combo = ttk.Combobox(dropdown_frame, textvariable=self.land_use_var,
                                 values=["Urban", "Agriculture", "Forest"], state="readonly", 
                                 width=15, style='Modern.TCombobox', font=('Arial', 10))
        land_combo.grid(row=0, column=3, padx=10, pady=8)
        
        # Button section
        button_frame = tk.Frame(scrollable_frame, bg='#f9fafb')
        button_frame.pack(fill='x', padx=20, pady=20)
        
        # Sample data button
        sample_btn = ttk.Button(button_frame, text="📝 Load Sample Data", 
                               command=self.load_sample_data, style='Sample.TButton')
        sample_btn.pack(side='left', padx=10)
        
        # Predict button (prominent)
        predict_btn = ttk.Button(button_frame, text="🔮 PREDICT RISK", 
                                command=self.predict_risk, style='Predict.TButton')
        predict_btn.pack(side='right', padx=10, ipadx=20, ipady=10)
        
        # Results section with cards
        results_frame = ttk.LabelFrame(scrollable_frame, text="📊 Risk Assessment Results", 
                                      padding=20, style='Card.TFrame')
        results_frame.pack(fill='x', padx=20, pady=10)
        
        # Flood risk card
        flood_card = tk.Frame(results_frame, bg='white', relief='raised', bd=2)
        flood_card.pack(side='left', fill='both', expand=True, padx=10, pady=10)
        
        tk.Label(flood_card, text="🌊", font=('Arial', 30), bg='white').pack(pady=10)
        tk.Label(flood_card, text="FLOOD RISK", font=('Arial', 12, 'bold'), 
                bg='white', fg='#1f2937').pack()
        self.flood_result = tk.Label(flood_card, text="-", font=("Arial", 16, "bold"), 
                                   bg='white', fg='#6b7280')
        self.flood_result.pack(pady=10)
        
        # Landslide risk card
        landslide_card = tk.Frame(results_frame, bg='white', relief='raised', bd=2)
        landslide_card.pack(side='right', fill='both', expand=True, padx=10, pady=10)
        
        tk.Label(landslide_card, text="🏔️", font=('Arial', 30), bg='white').pack(pady=10)
        tk.Label(landslide_card, text="LANDSLIDE RISK", font=('Arial', 12, 'bold'), 
                bg='white', fg='#1f2937').pack()
        self.landslide_result = tk.Label(landslide_card, text="-", font=("Arial", 16, "bold"), 
                                       bg='white', fg='#6b7280')
        self.landslide_result.pack(pady=10)
    
    def load_sample_data(self):
        """Load sample data into the form"""
        sample_data = {
            "Rainfall_mm": "400",
            "Temperature_C": "28",
            "Humidity_%": "85",
            "Soil_Moisture": "0.9",
            "Slope_Degree": "35",
            "Elevation_m": "500",
            "River_Distance_km": "2.0",
            "Vegetation_Index": "0.5",
            "Population_Density": "2000",
            "Previous_Floods": "2",
            "Previous_Landslides": "2"
        }
        
        for field, value in sample_data.items():
            if field in self.entries:
                self.entries[field].delete(0, tk.END)
                self.entries[field].insert(0, value)
        
        self.soil_type_var.set("Clay")
        self.land_use_var.set("Urban")
        messagebox.showinfo("Sample Data Loaded", "Sample data loaded successfully!")
    
    def predict_risk(self):
        """Make predictions based on input data"""
        try:
            # Collect input data
            input_data = {}
            
            # Get numerical values with proper validation
            for field_name, entry in self.entries.items():
                value = entry.get().strip()
                if not value:
                    messagebox.showerror("Error", f"Please enter {field_name.replace('_', ' ')}")
                    return
                
                try:
                    if field_name in ["Previous_Floods", "Previous_Landslides"]:
                        input_data[field_name] = int(float(value))
                    else:
                        input_data[field_name] = float(value)
                except ValueError:
                    messagebox.showerror("Error", f"Invalid number for {field_name.replace('_', ' ')}: '{value}'")
                    return
            
            # Get categorical values
            soil_type = self.soil_type_var.get().strip()
            land_use = self.land_use_var.get().strip()
            
            if not soil_type or not land_use:
                messagebox.showerror("Error", "Please select both Soil Type and Land Use")
                return
            
            # Create feature array in correct order
            feature_order = [
                "Rainfall_mm", "Temperature_C", "Humidity_%", "Soil_Moisture",
                "Soil_Type", "Slope_Degree", "Elevation_m", "River_Distance_km",
                "Vegetation_Index", "Population_Density", "Land_Use",
                "Previous_Floods", "Previous_Landslides"
            ]
            
            # Encode categorical variables
            soil_encoded = self.encoders["Soil_Type"].transform([soil_type])[0]
            land_encoded = self.encoders["Land_Use"].transform([land_use])[0]
            
            # Create ordered feature array
            features = []
            for feature in feature_order:
                if feature == "Soil_Type":
                    features.append(soil_encoded)
                elif feature == "Land_Use":
                    features.append(land_encoded)
                else:
                    features.append(input_data[feature])
            
            # Convert to numpy array and reshape
            user_array = np.array(features).reshape(1, -1)
            
            # Scale the data
            user_scaled = self.scaler.transform(user_array)
            
            # Make predictions
            flood_pred = self.flood_model.predict(user_scaled)[0]
            landslide_pred = self.landslide_model.predict(user_scaled)[0]
            
            # Update results
            flood_risk = "🚨 HIGH RISK" if flood_pred == 1 else "✅ LOW RISK"
            landslide_risk = "🚨 HIGH RISK" if landslide_pred == 1 else "✅ LOW RISK"
            
            flood_color = "#dc2626" if flood_pred == 1 else "#059669"
            landslide_color = "#dc2626" if landslide_pred == 1 else "#059669"
            
            self.flood_result.config(text=flood_risk, fg=flood_color)
            self.landslide_result.config(text=landslide_risk, fg=landslide_color)
            
            messagebox.showinfo("✅ Prediction Complete", 
                              f"Risk Assessment:\n\n🌊 Flood: {flood_risk}\n🏔️ Landslide: {landslide_risk}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    root.iconbitmap() if hasattr(root, 'iconbitmap') else None  # Remove default icon
    app = RiskPredictionApp(root)
    root.mainloop()