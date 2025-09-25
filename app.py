from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

# Load your trained model (optional for demo mode)
try:
    model = joblib.load('final_sih_waterborne_model.pkl')
    print("✅ Model loaded successfully!")
except:
    print("⚠️ Model not loaded - using demo mode")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            data = {
                'village_name': request.form.get('village_name', 'Unknown Village'),
                'water_ph': float(request.form['water_ph']),
                'water_turbidity': float(request.form['water_turbidity']),
                'bacterial_count': float(request.form['bacterial_count']),
                'rainfall_mm': float(request.form['rainfall_mm']),
                'temperature_c': float(request.form['temperature_c']),
                'humidity': float(request.form['humidity']),
                'is_monsoon': int(request.form['is_monsoon']),
                'latitude': float(request.form['latitude']),
                'longitude': float(request.form['longitude']),
                'population': float(request.form['population']),
                'population_density': float(request.form.get('population_density', 500)),
                'state': request.form.get('state', 'Assam')
            }
            
            # ===== SIH DEMO MODE PREDICTION ENGINE =====
            print("🎭 SIH DEMO MODE: Environmental Risk Assessment")
            print(f"📍 Village: {data['village_name']}, {data['state']}")
            print(f"👥 Population: {int(data['population'])}")
            print("=" * 50)
            
            # Initialize risk calculation
            risk_score = 0.0
            risk_factors = []
            
            # WATER QUALITY ANALYSIS (60% of total risk)
            print("💧 WATER QUALITY ANALYSIS:")
            
            # pH Analysis
            if data['water_ph'] < 6.0:
                risk_score += 0.25
                risk_factors.append("CRITICAL: Highly acidic water")
                print(f"  🔴 CRITICAL: pH {data['water_ph']} - Highly acidic")
            elif data['water_ph'] < 6.5:
                risk_score += 0.15
                risk_factors.append("HIGH: Acidic water conditions")
                print(f"  🟠 HIGH: pH {data['water_ph']} - Acidic conditions")
            elif data['water_ph'] > 8.5:
                risk_score += 0.10
                risk_factors.append("MODERATE: Alkaline water")
                print(f"  🟡 MODERATE: pH {data['water_ph']} - Alkaline water")
            else:
                print(f"  ✅ pH {data['water_ph']} - Within safe range")
            
            # Turbidity Analysis
            if data['water_turbidity'] > 20:
                risk_score += 0.20
                risk_factors.append("CRITICAL: Extremely turbid water")
                print(f"  🔴 CRITICAL: Turbidity {data['water_turbidity']} NTU - Heavily contaminated")
            elif data['water_turbidity'] > 5:
                risk_score += 0.15
                risk_factors.append("HIGH: Turbid water detected")
                print(f"  🟠 HIGH: Turbidity {data['water_turbidity']} NTU - Contaminated")
            else:
                print(f"  ✅ Turbidity {data['water_turbidity']} NTU - Clear water")
            
            # Bacterial Count Analysis  
            if data['bacterial_count'] > 2000:
                risk_score += 0.25
                risk_factors.append("CRITICAL: Dangerous bacterial contamination")
                print(f"  🔴 CRITICAL: {int(data['bacterial_count'])} CFU/ml - Extremely dangerous")
            elif data['bacterial_count'] > 1000:
                risk_score += 0.20
                risk_factors.append("HIGH: Significant bacterial contamination")
                print(f"  🟠 HIGH: {int(data['bacterial_count'])} CFU/ml - High contamination")
            elif data['bacterial_count'] > 100:
                risk_score += 0.15
                risk_factors.append("MODERATE: Bacterial contamination present")
                print(f"  🟡 MODERATE: {int(data['bacterial_count'])} CFU/ml - Some contamination")
            else:
                print(f"  ✅ {int(data['bacterial_count'])} CFU/ml - Safe bacterial levels")
            
            # WEATHER CONDITIONS ANALYSIS (30% of total risk)
            print("\n🌦️ WEATHER CONDITIONS ANALYSIS:")
            
            # Monsoon Season
            if data['is_monsoon'] == 1:
                risk_score += 0.15
                risk_factors.append("HIGH: Monsoon season increases contamination risk")
                print(f"  🟠 MONSOON ACTIVE: Increased water contamination risk")
            else:
                print(f"  ✅ DRY SEASON: Lower contamination risk")
            
            # Rainfall Analysis
            if data['rainfall_mm'] > 100:
                risk_score += 0.15
                risk_factors.append("HIGH: Heavy rainfall causing runoff contamination")
                print(f"  🟠 HEAVY RAIN: {data['rainfall_mm']}mm - Runoff contamination")
            elif data['rainfall_mm'] > 50:
                risk_score += 0.08
                risk_factors.append("MODERATE: Moderate rainfall")
                print(f"  🟡 MODERATE RAIN: {data['rainfall_mm']}mm")
            else:
                print(f"  ✅ LOW RAINFALL: {data['rainfall_mm']}mm - Minimal risk")
                
            # Humidity Analysis
            if data['humidity'] > 85:
                risk_score += 0.10
                risk_factors.append("HIGH: Very high humidity promoting bacterial growth")
                print(f"  🟠 HIGH HUMIDITY: {data['humidity']}% - Bacterial growth conditions")
            elif data['humidity'] > 70:
                risk_score += 0.05
                risk_factors.append("MODERATE: High humidity")
                print(f"  🟡 MODERATE HUMIDITY: {data['humidity']}%")
            else:
                print(f"  ✅ NORMAL HUMIDITY: {data['humidity']}%")
            
            # Temperature Analysis
            if data['temperature_c'] > 32:
                risk_score += 0.05
                risk_factors.append("MODERATE: High temperature favoring pathogen growth")
                print(f"  🟡 HIGH TEMP: {data['temperature_c']}°C - Pathogen-friendly")
            else:
                print(f"  ✅ NORMAL TEMP: {data['temperature_c']}°C")
            
            # POPULATION RISK FACTOR (10% of total risk)
            print("\n👥 POPULATION RISK ANALYSIS:")
            if data['population'] > 1500:
                risk_score += 0.08
                risk_factors.append("HIGH: Large population at risk")
                print(f"  🟠 LARGE POPULATION: {int(data['population'])} people at risk")
            elif data['population'] > 1000:
                risk_score += 0.05
                risk_factors.append("MODERATE: Moderate population density")
                print(f"  🟡 MODERATE POPULATION: {int(data['population'])} people")
            else:
                print(f"  ✅ SMALL POPULATION: {int(data['population'])} people")
            
            # Final Risk Calculation
            probability = min(risk_score, 0.95)  # Cap at 95%
            
            print("\n" + "=" * 50)
            print(f"🎯 RISK FACTORS IDENTIFIED: {len(risk_factors)}")
            for i, factor in enumerate(risk_factors, 1):
                print(f"  {i}. {factor}")
            
            print(f"\n✅ FINAL RISK ASSESSMENT: {probability:.3f} ({probability*100:.1f}%)")
            print("=" * 50)
            
            outbreak_predicted = probability >= 0.3  # Your optimal threshold
            
            # Risk level classification
            if probability >= 0.7:
                risk_level = "CRITICAL"
                risk_color = "#dc3545"
                actions = [
                    "IMMEDIATE water source shutdown and disinfection",
                    "Emergency medical team deployment",
                    "Mass community evacuation if necessary", 
                    "Full outbreak protocol activation",
                    "Contact state health authorities immediately"
                ]
            elif probability >= 0.3:
                risk_level = "HIGH" 
                risk_color = "#fd7e14"
                actions = [
                    "Enhanced ASHA worker deployment within 24 hours",
                    "Immediate comprehensive water quality testing", 
                    "Launch intensive community hygiene campaigns",
                    "Pre-position medical supplies and ORS kits",
                    "Establish additional health monitoring checkpoints"
                ]
            elif probability >= 0.1:
                risk_level = "MODERATE"
                risk_color = "#ffc107" 
                actions = [
                    "Routine water testing and quality monitoring",
                    "Community awareness and education programs",
                    "Regular health monitoring by ASHA workers", 
                    "Preventive hygiene measure distribution",
                    "Weekly health status reviews"
                ]
            else:
                risk_level = "LOW"
                risk_color = "#28a745"
                actions = [
                    "Continue regular surveillance protocols",
                    "Maintain standard hygiene practices",
                    "Monthly routine health checkups",
                    "Standard water quality monitoring",
                    "Community health education maintenance"
                ]
            
            # Calculate population at risk
            population_at_risk = int(data['population']) if outbreak_predicted else 0
            if outbreak_predicted:
                print(f"⚠️ OUTBREAK PREDICTED: {population_at_risk} people at immediate risk")
            else:
                print(f"✅ LOW RISK: Minimal threat to {int(data['population'])} residents")
                
            result = {
                'outbreak_predicted': outbreak_predicted,
                'probability': round(probability, 3),
                'risk_level': risk_level,
                'risk_color': risk_color,
                'confidence': f"{probability*100:.1f}%",
                'village_data': data,
                'actions': actions,
                'diseases_covered': ['Diarrhea', 'Cholera', 'Typhoid', 'Hepatitis A/E'],
                'early_warning_days': '3-7 days',
                'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M'),
                'population_at_risk': population_at_risk,
                'risk_factors': risk_factors
            }
            
            return render_template('result.html', result=result)
            
        except Exception as e:
            error_msg = f"Prediction Error: {str(e)}"
            print(f"❌ ERROR: {error_msg}")
            return render_template('predict.html', error=error_msg)
    
    return render_template('predict.html')

@app.route('/demo')
def demo():
    # Pre-filled demo scenarios for SIH presentation
    scenarios = {
        'high_risk': {
            'village_name': 'Dibrugarh Village (Monsoon-Affected)',
            'water_ph': 6.2, 'water_turbidity': 25.0, 'bacterial_count': 2500,
            'rainfall_mm': 120, 'temperature_c': 32, 'humidity': 90,
            'is_monsoon': 1, 'latitude': 27.4728, 'longitude': 94.9120,
            'population': 1500, 'state': 'Assam'
        },
        'low_risk': {
            'village_name': 'Shillong Village (Dry Season)',
            'water_ph': 7.5, 'water_turbidity': 2.1, 'bacterial_count': 50,
            'rainfall_mm': 15, 'temperature_c': 22, 'humidity': 65,
            'is_monsoon': 0, 'latitude': 25.5788, 'longitude': 91.8933,
            'population': 800, 'state': 'Meghalaya'
        }
    }
    return render_template('demo.html', scenarios=scenarios)

if __name__ == '__main__':
    print("🌊 SIH 2025 Environmental Outbreak Prediction System")
    print("🎯 Ready for Internal Hackathon Demonstration")
    print("📊 Advanced Risk Assessment Engine Activated")
    app.run(debug=True, host='0.0.0.0', port=5000)
