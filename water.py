import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings

# Suppress warnings for clean output
warnings.filterwarnings("ignore")

# --- 1. Data Loading and Preparation (Using the uploaded file) ---

FILE_NAME = "irrigation_water_database_500.csv"
try:
    water_df = pd.read_csv(FILE_NAME)
except FileNotFoundError:
    print(f"Error: The file '{FILE_NAME}' was not found.")
    print("Please ensure the file is saved correctly in the same directory.")
    exit()

# Define features for ML model
ml_features = ['EC_dS_per_m', 'pH', 'SAR', 'Cl_mg_per_L', 'NO3_mg_per_L']
target = 'suitability_score'

# Map the text suitability column ('final_suitability') to a numerical score for ML training
suitability_mapping = {
    'Excellent': 95,
    'Medium': 70,
    'Not suitable': 40,
    'Poor': 50
}
water_df[target] = water_df['final_suitability'].map(suitability_mapping).fillna(50) 

# --- Prepare data for ML model ---
X = water_df[ml_features].copy()
y = water_df[target].copy()

imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X_imputed = imputer.fit_transform(X)
X_imputed_df = pd.DataFrame(X_imputed, columns=ml_features)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed_df)

# --- 2. Train the Neural Network (MLP Regressor) ---

mlp_model = MLPRegressor(
    hidden_layer_sizes=(100, 50),
    max_iter=500,
    random_state=42,
    solver='adam',
    early_stopping=True
)
mlp_model.fit(X_scaled, y)

# --- 3. Rule-Based Classification System (Decisive and Realistic) ---

def classify_water_suitability(user_params, predicted_score):
    """
    Classifies water suitability (chemical) and safety (microbial) and generates specific advice.
    """
    # 1. Chemical/Physical Suitability (Overall Status)
    if predicted_score >= 90:
        status_text = "Excellent"
        status_emoji = "✅"
    elif predicted_score >= 70:
        status_text = "Moderate"
        status_emoji = "⚠️"
    else:
        status_text = "Unsuitable"
        status_emoji = "❌"

    # 2. Direct Use Safety (Microbial Status)
    microbe_level = user_params['e_coli']
    if microbe_level > 100:
        safety_status = "Unsafe: Requires Mandatory Disinfection."
    elif microbe_level > 10:
        safety_status = "Risky: Needs Disinfection for Produce Safety."
    else:
        safety_status = "Safe: Can be used directly."
        
    # 3. Advice Generation (Highly Specific and Actionable)
    advice_lines = []
    
    # a. Microbe/Health Advice (CRITICAL)
    if "Disinfection" in safety_status:
        advice_lines.append(
            f"🚨 HEALTH & CROP SAFETY: E. coli count ({microbe_level:.0f} CFU) is high. Implement **Chlorination (with settling)** or UV treatment before irrigation, especially for food crops."
        )

    # b. Salinity Hazard Advice (EC)
    if user_params['ec'] > 3.0:
        advice_lines.append(f"➤ SALINITY: High EC ({user_params['ec']:.2f} dS/m) requires **increased leaching** and improving soil permeability. Switch to drip irrigation if possible.")
    
    # c. Sodium Hazard Advice (SAR)
    if user_params['sar'] > 9.0:
        advice_lines.append(f"➤ SODIUM HAZARD: High SAR ({user_params['sar']:.1f}) damages soil structure. **Apply Gypsum** directly to the soil to replace sodium with calcium.")
    
    # d. Toxicity Advice (Chloride)
    if user_params['chloride'] > 350:
        advice_lines.append(f"➤ TOXICITY (Chloride): Severe risk of leaf burn (>350 mg/L). Use **micro-sprinklers or drip irrigation** to avoid wetting leaves.")
    
    # e. pH Advice (Alkalinity)
    if user_params['ph'] > 8.0:
        advice_lines.append(f"➤ ALKALINITY: High pH ({user_params['ph']:.1f}) can reduce nutrient uptake. Consider adding **sulfuric acid or acidifying fertilizers** to the irrigation water.")

    # f. Residual Chlorine Advice (Soil Health)
    if user_params['residual_chlorine'] > 0.5:
        advice_lines.append(f"➤ CHLORINE: High residual chlorine kills beneficial microbes. **Aerate the water** in a storage tank for 24 hours before irrigation.")
        
    # g. Overall Fallback
    if not advice_lines:
        advice_lines.append("➤ Overall quality is high. Maintain regular testing to ensure continued safety and suitability.")
    
    return status_text, status_emoji, safety_status, advice_lines

# --- 4. User Input Function (INTERACTIVE TERMINAL INPUT) ---

def get_user_input():
    """Prompts the user for Wilaya and 6 key water parameters via terminal input."""
    print("\n" + "="*60)
    print("         💧 Irrigation Water Quality Analyzer 💧")
    print("="*60)
    
    wilaya = input("🌍 Enter Wilaya or Source Location: ").strip().title()

    params = {}
    print("\n🔬 Enter the 6 key water parameters (Numerical Values):")
    try:
        params['ec'] = float(input("   1. EC (dS/m): "))
        params['sar'] = float(input("   2. SAR: "))
        params['chloride'] = float(input("   3. Chloride (Cl mg/L): "))
        params['ph'] = float(input("   4. pH: "))
        params['e_coli'] = float(input("   5. E. coli (CFU/100mL): ")) 
        params['residual_chlorine'] = float(input("   6. Residual Chlorine (mg/L): "))
        params['no3'] = 10.0 

    except ValueError:
        print("\n❌ Invalid Input: Please ensure all parameters are numerical values.")
        return None, None
    except EOFError:
        print("\n❌ Input Error: Terminal does not support interactive input.")
        return None, None
        
    return wilaya, params

# --- 5. Main Execution Function ---

def run_analysis():
    """Main function to handle input, analysis, and English output."""
    wilaya, user_params = get_user_input()
    if not wilaya or not user_params:
        return

    print("\n... Running Water Quality Analysis ...")

    # --- Predict Overall Water Suitability Score (ML) ---
    input_ml = pd.DataFrame([{
        'EC_dS_per_m': user_params['ec'],
        'pH': user_params['ph'],
        'SAR': user_params['sar'],
        'Cl_mg_per_L': user_params['chloride'],
        'NO3_mg_per_L': user_params['no3'] 
    }])
    
    input_ml_scaled = scaler.transform(input_ml[ml_features])
    predicted_score = mlp_model.predict(input_ml_scaled)[0]
    predicted_score = np.clip(predicted_score, 0, 100)
    
    # --- Classify and Generate Advice (Rule-Based) ---
    status_text, status_emoji, safety_status, advice_lines = classify_water_suitability(user_params, predicted_score)
    
    # --- Final Output Formatting (English) ---

    print("\n" + "=" * 60)
    print("          🌊 Irrigation Water Quality Report 🌊")
    print("=" * 60)
    
    print(f"🌍 Source Location: {wilaya}")
    # Overall Suitability Classification
    print(f"💧 **Overall Suitability (Chemical):** {status_text} {status_emoji} ({predicted_score:.1f}%)")
    # Direct Use Safety Classification
    print(f"🧪 **Direct Use Safety (Microbial):** {safety_status}")
    print("-" * 60)
    
    print("💡 Detailed Treatment and Usage Advice:")
    for line in advice_lines:
        print(line)
        
    print("=" * 60)


# Execute the main function to start the interactive session in the Terminal
if __name__ == "__main__":
    run_analysis()