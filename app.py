from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from preprocessing import DataPreprocessor

app = Flask(__name__)

# Initialize and train models
preprocessor = DataPreprocessor()
df = preprocessor.create_synthetic_dataset(1000)
X_flood_res, y_flood_res, X_land_res, y_land_res, X_scaled = preprocessor.preprocess_training_data(df)

# Train models
flood_model = RandomForestClassifier(n_estimators=100, random_state=42)
flood_model.fit(X_flood_res, y_flood_res)

landslide_model = LogisticRegression(max_iter=500)
landslide_model.fit(X_land_res, y_land_res)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = {
            'Rainfall_mm': float(request.form['rainfall']),
            'Temperature_C': float(request.form['temperature']),
            'Humidity_%': float(request.form['humidity']),
            'Soil_Moisture': float(request.form['soilMoisture']),
            'Slope_Degree': float(request.form['slope']),
            'Elevation_m': float(request.form['elevation']),
            'River_Distance_km': float(request.form['riverDistance']),
            'Vegetation_Index': float(request.form['vegetation']),
            'Population_Density': float(request.form['population']),
            'Previous_Floods': int(request.form['floods']),
            'Previous_Landslides': int(request.form['landslides']),
            'Soil_Type': request.form['soilType'],
            'Land_Use': request.form['landUse']
        }
        
        # Validate data
        preprocessor.validate_input_data(data)
        
        # Use realistic geographical prediction rules
        flood_pred = predict_flood_risk(data)
        landslide_pred = predict_landslide_risk(data)
        
        # Calculate probabilities based on risk factors
        flood_prob = calculate_flood_probability(data)
        landslide_prob = calculate_landslide_probability(data)
        
        return jsonify({
            'success': True,
            'flood_risk': 'HIGH' if flood_pred == 1 else 'LOW',
            'landslide_risk': 'HIGH' if landslide_pred == 1 else 'LOW',
            'flood_probability': round(flood_prob * 100, 1),
            'landslide_probability': round(landslide_prob * 100, 1)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

def predict_flood_risk(data):
    """Realistic flood risk prediction"""
    return (
        # High rainfall + low elevation (coastal/flat areas)
        (data['Rainfall_mm'] > 300 and data['Elevation_m'] < 100) or
        # Heavy rainfall + close to river + poor drainage
        (data['Rainfall_mm'] > 250 and data['River_Distance_km'] < 3 and data['Soil_Moisture'] > 0.6) or
        # Urban flooding - high population density + heavy rain
        (data['Rainfall_mm'] > 200 and data['Population_Density'] > 5000 and data['Land_Use'] == 'Urban') or
        # Historical flood pattern
        (data['Previous_Floods'] > 2 and data['Rainfall_mm'] > 150)
    )

def predict_landslide_risk(data):
    """Realistic landslide risk prediction - requires slope"""
    return data['Slope_Degree'] > 15 and (
        (data['Slope_Degree'] > 30 and data['Rainfall_mm'] > 250 and data['Previous_Landslides'] > 0) or
        (data['Slope_Degree'] > 25 and data['Rainfall_mm'] > 300 and data['Soil_Type'] == 'Clay') or
        (data['Slope_Degree'] > 35 and data['Rainfall_mm'] > 200)
    )

def calculate_flood_probability(data):
    """Calculate flood probability percentage"""
    prob = 0.1  # Base probability
    if data['Rainfall_mm'] > 300: prob += 0.3
    if data['Elevation_m'] < 100: prob += 0.2
    if data['River_Distance_km'] < 5: prob += 0.2
    if data['Population_Density'] > 5000: prob += 0.15
    if data['Previous_Floods'] > 2: prob += 0.1
    return min(prob, 0.95)

def calculate_landslide_probability(data):
    """Calculate landslide probability percentage"""
    if data['Slope_Degree'] <= 15: return 0.05  # Very low risk for flat areas
    prob = 0.1  # Base probability
    if data['Slope_Degree'] > 30: prob += 0.3
    if data['Rainfall_mm'] > 250: prob += 0.2
    if data['Soil_Type'] == 'Clay': prob += 0.15
    if data['Previous_Landslides'] > 1: prob += 0.2
    return min(prob, 0.95)

@app.route('/sample/<int:scenario>')
def get_sample_data(scenario):
    samples = {
        1: {  # BOTH LOW RISK
            'rainfall': 80, 'temperature': 30, 'humidity': 40, 'soilMoisture': 0.2,
            'slope': 5, 'elevation': 500, 'riverDistance': 20.0, 'vegetation': 0.2,
            'population': 500, 'floods': 0, 'landslides': 0, 'soilType': 'Sandy', 'landUse': 'Agriculture'
        },
        2: {  # BOTH HIGH RISK
            'rainfall': 450, 'temperature': 28, 'humidity': 90, 'soilMoisture': 0.9,
            'slope': 45, 'elevation': 80, 'riverDistance': 1.0, 'vegetation': 0.4,
            'population': 6000, 'floods': 4, 'landslides': 3, 'soilType': 'Clay', 'landUse': 'Urban'
        },
        3: {  # HIGH FLOOD, LOW LANDSLIDE
            'rainfall': 350, 'temperature': 32, 'humidity': 80, 'soilMoisture': 0.7,
            'slope': 2, 'elevation': 15, 'riverDistance': 5.0, 'vegetation': 0.3,
            'population': 8000, 'floods': 3, 'landslides': 0, 'soilType': 'Clay', 'landUse': 'Urban'
        },
        4: {  # LOW FLOOD, HIGH LANDSLIDE
            'rainfall': 280, 'temperature': 22, 'humidity': 70, 'soilMoisture': 0.5,
            'slope': 40, 'elevation': 1200, 'riverDistance': 8.0, 'vegetation': 0.8,
            'population': 800, 'floods': 0, 'landslides': 2, 'soilType': 'Clay', 'landUse': 'Forest'
        }
    }
    return jsonify(samples.get(scenario, {}))

if __name__ == '__main__':
    app.run(debug=True, port=5000)