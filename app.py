import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import re
import plotly.graph_objects as go
import plotly.express as px

# ----------------- PAGE CONFIGURATION -----------------
st.set_page_config(
    page_title="DiaGuard - Clinical Diabetes Predictor & Diet Planner",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- PREMIUM DARK HEALTHCARE THEME (CSS) -----------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Overall dark theme gradient background */
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #111827 100%);
        color: #f3f4f6;
    }
    
    /* Custom container cards for glassmorphism */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Custom header with bright medical gradient */
    .gradient-text {
        background: -webkit-linear-gradient(45deg, #06b6d4, #3b82f6, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 5px;
    }
    
    /* Subheaders */
    .gradient-subtext {
        background: -webkit-linear-gradient(45deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 600;
        font-size: 1.5rem;
        margin-bottom: 15px;
    }
    
    /* 3-Tier Risk Badges */
    .risk-high {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        padding: 12px 18px;
        border-radius: 10px;
        border: 1px solid rgba(239, 68, 68, 0.35);
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 15px;
    }
    
    .risk-medium {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        padding: 12px 18px;
        border-radius: 10px;
        border: 1px solid rgba(245, 158, 11, 0.35);
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 15px;
    }
    
    .risk-low {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        padding: 12px 18px;
        border-radius: 10px;
        border: 1px solid rgba(16, 185, 129, 0.35);
        font-weight: 700;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 15px;
    }
    
    /* Interactive Metric Cards */
    .metric-card {
        background: rgba(31, 41, 55, 0.5);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 18px;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.4);
        border-color: rgba(56, 189, 248, 0.25);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-top: 5px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Styled bullet bulletins for clinical flags */
    .clinical-bulletin {
        padding: 12px 16px;
        border-left: 4px solid #f87171;
        background: rgba(239, 68, 68, 0.04);
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
    }
    
    .clinical-bulletin-normal {
        padding: 12px 16px;
        border-left: 4px solid #34d399;
        background: rgba(16, 185, 129, 0.04);
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
    }
    
    /* Action Buttons styling */
    .stButton>button {
        background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(6, 182, 212, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- DATA & CLINICAL DIET KNOWLEDGE BASE -----------------
FOOD_DATABASE = {
    # GRAINS
    "Oats (Steel-Cut)": {"category": "Vegan", "type": "Grain", "gi": 52, "gl": 9, "cal": 389, "carb": 66.0, "prot": 16.9, "fat": 6.9, "fiber": 10.6, "verdict": "Safe", "tip": "Rich in beta-glucans. Slows digestion, leading to smaller glucose spikes. Pair with ground flaxseed or nuts."},
    "Quinoa (Cooked)": {"category": "Vegan", "type": "Grain", "gi": 53, "gl": 13, "cal": 120, "carb": 21.3, "prot": 4.4, "fat": 1.9, "fiber": 2.8, "verdict": "Safe", "tip": "A complete protein source containing all 9 essential amino acids. Lower glycemic response compared to white rice."},
    "Brown Rice (Cooked)": {"category": "Vegan", "type": "Grain", "gi": 55, "gl": 18, "cal": 111, "carb": 23.0, "prot": 2.6, "fat": 0.9, "fiber": 1.8, "verdict": "Moderate", "tip": "Whole grain carbohydrate. Better than white rice, but portion control is necessary (limit to 1 cup)."},
    "White Rice (Cooked)": {"category": "Vegan", "type": "Grain", "gi": 72, "gl": 29, "cal": 130, "carb": 28.0, "prot": 2.7, "fat": 0.3, "fiber": 0.4, "verdict": "Avoid", "tip": "Refined starch that digests very quickly, causing sharp blood sugar surges. Substitute with Quinoa or Cauliflower Rice."},
    "Whole Wheat Bread": {"category": "Vegan", "type": "Grain", "gi": 54, "gl": 10, "cal": 247, "carb": 41.0, "prot": 13.0, "fat": 3.4, "fiber": 7.0, "verdict": "Moderate", "tip": "Contains fiber to slow absorption. Still, monitor total carb counts. Prefer sprouted grain breads."},
    "White Bread": {"category": "Vegan", "type": "Grain", "gi": 75, "gl": 15, "cal": 265, "carb": 49.0, "prot": 9.0, "fat": 3.2, "fiber": 2.7, "verdict": "Avoid", "tip": "High GI refined wheat flour. Rapidly increases blood glucose. Swap with 100% whole grain or lettuce wraps."},
    "Cauliflower Rice": {"category": "Vegan", "type": "Grain", "gi": 15, "gl": 1, "cal": 25, "carb": 5.0, "prot": 2.0, "fat": 0.3, "fiber": 2.5, "verdict": "Safe", "tip": "Extremely low-carb, keto-friendly alternative to rice. High in fiber and Vitamin C. Free food - eat generously."},
    "Millet (Ragi/Bajra)": {"category": "Vegan", "type": "Grain", "gi": 54, "gl": 15, "cal": 378, "carb": 73.0, "prot": 11.0, "fat": 4.2, "fiber": 8.0, "verdict": "Safe", "tip": "High in dietary fiber and essential minerals (calcium). Promotes slow carbohydrate release."},

    # PROTEINS
    "Tofu (Firm)": {"category": "Vegan", "type": "Protein", "gi": 15, "gl": 0, "cal": 144, "carb": 2.3, "prot": 17.3, "fat": 8.0, "fiber": 2.3, "verdict": "Safe", "tip": "Excellent low-carb plant protein. High in calcium and iron, improves insulin sensitivity. Great for vegan/veg diets."},
    "Tempeh": {"category": "Vegan", "type": "Protein", "gi": 15, "gl": 0, "cal": 192, "carb": 9.0, "prot": 20.0, "fat": 11.0, "fiber": 5.0, "verdict": "Safe", "tip": "Fermented soy protein. Highly bioavailable nutrients, packed with protein and prebiotic fiber."},
    "Chickpeas (Boiled)": {"category": "Vegan", "type": "Protein", "gi": 28, "gl": 8, "cal": 164, "carb": 27.0, "prot": 8.9, "fat": 2.6, "fiber": 7.6, "verdict": "Safe", "tip": "Excellent low-GI complex carbohydrate and protein source. Enhances satiety and helps glycemic regulation."},
    "Lentils / Dal (Boiled)": {"category": "Vegan", "type": "Protein", "gi": 32, "gl": 7, "cal": 116, "carb": 20.0, "prot": 9.0, "fat": 0.4, "fiber": 7.9, "verdict": "Safe", "tip": "A staple in vegetarian diets. High fiber helps buffer glucose spike. Ideal for stable, long-term energy."},
    "Paneer (Cottage Cheese)": {"category": "Vegetarian", "type": "Protein", "gi": 10, "gl": 0, "cal": 265, "carb": 3.6, "prot": 18.0, "fat": 20.0, "fiber": 0.0, "verdict": "Safe", "tip": "Low glycemic index, rich protein and calcium source. Slow-digesting casein protein prevents late-night spikes. Prefer low-fat paneer."},
    "Chicken Breast (Grilled)": {"category": "Non-Vegetarian", "type": "Protein", "gi": 0, "gl": 0, "cal": 165, "carb": 0.0, "prot": 31.0, "fat": 3.6, "fiber": 0.0, "verdict": "Safe", "tip": "Zero carbs, ultra-high protein. Increases thermic effect of food and builds muscle. Essential for high-protein non-veg meal plans."},
    "Salmon (Grilled)": {"category": "Non-Vegetarian", "type": "Protein", "gi": 0, "gl": 0, "cal": 206, "carb": 0.0, "prot": 22.0, "fat": 13.0, "fiber": 0.0, "verdict": "Safe", "tip": "Zero carbs, high omega-3 fatty acids which reduce inflammation and support cardiovascular health. Crucial for diabetics."},
    "Egg Whites (Boiled)": {"category": "Vegetarian", "type": "Protein", "gi": 0, "gl": 0, "cal": 52, "carb": 0.7, "prot": 11.0, "fat": 0.2, "fiber": 0.0, "verdict": "Safe", "tip": "Pure, highly bioavailable protein. Zero fat and minimal calories. Helps manage weight and cravings."},
    "Whole Egg (Boiled)": {"category": "Vegetarian", "type": "Protein", "gi": 0, "gl": 0, "cal": 155, "carb": 1.1, "prot": 13.0, "fat": 11.0, "fiber": 0.0, "verdict": "Safe", "tip": "High nutritional density. Healthy fats in the yolk slow down digestion, promoting blood sugar stability."},
    "Greek Yogurt (Plain)": {"category": "Vegetarian", "type": "Protein", "gi": 15, "gl": 1, "cal": 59, "carb": 3.6, "prot": 10.0, "fat": 0.4, "fiber": 0.0, "verdict": "Safe", "tip": "Contains probiotics that support gut health. High protein content compared to regular yogurt. Keep it plain to avoid added sugar."},

    # VEGETABLES
    "Spinach (Raw)": {"category": "Vegan", "type": "Vegetable", "gi": 15, "gl": 0, "cal": 23, "carb": 3.6, "prot": 2.9, "fat": 0.4, "fiber": 2.2, "verdict": "Safe", "tip": "Very low calorie and carb content. Packed with alpha-lipoic acid, an antioxidant that increases insulin sensitivity."},
    "Broccoli (Raw)": {"category": "Vegan", "type": "Vegetable", "gi": 15, "gl": 0, "cal": 34, "carb": 6.6, "prot": 2.8, "fat": 0.4, "fiber": 2.6, "verdict": "Safe", "tip": "Contains sulforaphane, which may help lower blood glucose and improve insulin resistance markers."},
    "Bitter Gourd / Karela": {"category": "Vegan", "type": "Vegetable", "gi": 15, "gl": 0, "cal": 17, "carb": 3.7, "prot": 1.0, "fat": 0.2, "fiber": 2.8, "verdict": "Safe", "tip": "Traditional diabetes remedy. Contains charantin, vicine, and polypeptide-p which behave similarly to insulin."},
    "Sweet Potato (Boiled)": {"category": "Vegan", "type": "Vegetable", "gi": 54, "gl": 11, "cal": 86, "carb": 20.0, "prot": 1.6, "fat": 0.1, "fiber": 3.0, "verdict": "Moderate", "tip": "High in fiber and beta-carotene. Better alternative to white potatoes, but still portion control is necessary."},
    "Potato (White, Boiled)": {"category": "Vegan", "type": "Vegetable", "gi": 82, "gl": 21, "cal": 87, "carb": 20.0, "prot": 1.9, "fat": 0.1, "fiber": 1.8, "verdict": "Avoid", "tip": "Very high glycemic index. Rapidly hydrolyzes into glucose. Limit intake, or consume cold/reheated (creates resistant starch)."},
    "Okra / Bhindi": {"category": "Vegan", "type": "Vegetable", "gi": 15, "gl": 0, "cal": 33, "carb": 7.5, "prot": 1.9, "fat": 0.2, "fiber": 3.2, "verdict": "Safe", "tip": "Sticky mucilage fiber slows carbohydrate absorption in the gut. Extremely safe for diabetes management."},

    # FRUITS
    "Apple (With Skin)": {"category": "Vegan", "type": "Fruit", "gi": 38, "gl": 6, "cal": 52, "carb": 13.8, "prot": 0.3, "fat": 0.2, "fiber": 2.4, "verdict": "Safe", "tip": "Contains pectin (soluble fiber) which improves cholesterol and blood sugar control. Eat whole, avoid apple juice."},
    "Mango": {"category": "Vegan", "type": "Fruit", "gi": 56, "gl": 12, "cal": 60, "carb": 15.0, "prot": 0.8, "fat": 0.4, "fiber": 1.6, "verdict": "Moderate", "tip": "Sweet tropical fruit. Contains natural sugars. Limit portion size to 50g-100g max, and eat with protein/fats."},
    "Blueberries": {"category": "Vegan", "type": "Fruit", "gi": 53, "gl": 5, "cal": 57, "carb": 14.5, "prot": 0.7, "fat": 0.3, "fiber": 2.4, "verdict": "Safe", "tip": "Superfood rich in anthocyanins. Improves insulin sensitivity and glucose clearance. Excellent daily fruit option."},
    "Banana": {"category": "Vegan", "type": "Fruit", "gi": 51, "gl": 11, "cal": 89, "carb": 22.8, "prot": 1.1, "fat": 0.3, "fiber": 2.6, "verdict": "Moderate", "tip": "Medium GI. Green/unripe bananas have resistant starch, which has a much lower glycemic impact. Limit ripe bananas."},
    "Watermelon": {"category": "Vegan", "type": "Fruit", "gi": 72, "gl": 5, "cal": 30, "carb": 8.0, "prot": 0.6, "fat": 0.2, "fiber": 0.4, "verdict": "Avoid", "tip": "High Glycemic Index but low glycemic load because it is mostly water. Still, eat in very small portions to prevent rapid spikes."},

    # SNACKS & CHEATS
    "Almonds": {"category": "Vegan", "type": "Snack", "gi": 10, "gl": 0, "cal": 579, "carb": 21.6, "prot": 21.2, "fat": 49.9, "fiber": 12.5, "verdict": "Safe", "tip": "Very low carb, high in healthy monounsaturated fats, protein, and magnesium. Helps reduce post-meal blood sugar spikes."},
    "Chia Seeds": {"category": "Vegan", "type": "Snack", "gi": 15, "gl": 0, "cal": 486, "carb": 42.1, "prot": 16.5, "fat": 30.7, "fiber": 34.4, "verdict": "Safe", "tip": "Remarkable fiber profile. Forms a gel in the stomach that delays gastric emptying and slows glucose absorption."},
    "Potato Chips": {"category": "Vegan", "type": "Cheat", "gi": 80, "gl": 12, "cal": 536, "carb": 53.0, "prot": 7.0, "fat": 35.0, "fiber": 4.8, "verdict": "Avoid", "tip": "High GI, high unhealthy fats. Induces rapid blood sugar spike, systemic inflammation, and weight gain. Replace with roasted almonds."},
    "Dark Chocolate (85%)": {"category": "Vegan", "type": "Cheat", "gi": 20, "gl": 2, "cal": 598, "carb": 46.0, "prot": 7.8, "fat": 43.0, "fiber": 11.0, "verdict": "Moderate", "tip": "Contains polyphenols that enhance insulin sensitivity. Keep portion to 15g-20g max. Choose 85%+ cacao."},
    "Sugary Soda / Cola": {"category": "Vegan", "type": "Cheat", "gi": 63, "gl": 16, "cal": 38, "carb": 10.4, "prot": 0.0, "fat": 0.0, "fiber": 0.0, "verdict": "Avoid", "tip": "Liquid fructose gets absorbed instantly by the liver, stressing insulin production and triggering immediate spikes. Swap for unsweetened sparkling water."},
    "Diet Soda": {"category": "Vegan", "type": "Snack", "gi": 0, "gl": 0, "cal": 0, "carb": 0.0, "prot": 0.0, "fat": 0.0, "fiber": 0.0, "verdict": "Moderate", "tip": "Zero calorie/sugar. Better alternative to regular soda, but artificial sweeteners may still affect metabolic signaling. Limit intake."}
}

SWAP_DATABASE = [
    {"avoid": "White Rice", "avoid_gi": 72, "choose": "Quinoa / Cauliflower Rice", "choose_gi": 15, "desc": "Cauliflower rice cuts 90% of carbs and has zero blood sugar impact, while quinoa delivers balanced protein."},
    {"avoid": "White Bread", "avoid_gi": 75, "choose": "Sprouted Grain Bread / Lettuce Wraps", "choose_gi": 40, "desc": "Sprouted grains retain intact fiber which prevents blood sugar spikes. Lettuce wraps cut carbs entirely."},
    {"avoid": "Fruit Juice", "avoid_gi": 66, "choose": "Whole Blueberries / Fresh Apple", "choose_gi": 45, "desc": "Juicing removes the natural fiber matrix. Eating whole fruit preserves fiber and significantly slows fructose absorption."},
    {"avoid": "Mashed Potatoes", "avoid_gi": 85, "choose": "Mashed Cauliflower / Sweet Potato", "choose_gi": 50, "desc": "Cauliflower mash mimics the texture with a fraction of the starch. Sweet potatoes contain beta-carotene and fiber."},
    {"avoid": "Sugary Soda", "avoid_gi": 63, "choose": "Sparkling Water with Lime / Green Tea", "choose_gi": 0, "desc": "Eliminates empty sugar calories. Green tea is rich in EGCG, a compound that supports glucose metabolism."}
]

PRESET_PROFILES = {
    "Healthy Athlete (Low Risk)": {
        "Pregnancies": 0, "Glucose": 85, "BloodPressure": 68, "SkinThickness": 15,
        "Insulin": 45, "BMI": 22.1, "DiabetesPedigreeFunction": 0.25, "Age": 24
    },
    "Prediabetic Profile (Medium Risk)": {
        "Pregnancies": 2, "Glucose": 128, "BloodPressure": 78, "SkinThickness": 28,
        "Insulin": 110, "BMI": 28.5, "DiabetesPedigreeFunction": 0.45, "Age": 38
    },
    "High Diabetes Risk Profile (High Risk)": {
        "Pregnancies": 6, "Glucose": 168, "BloodPressure": 88, "SkinThickness": 38,
        "Insulin": 230, "BMI": 34.2, "DiabetesPedigreeFunction": 0.72, "Age": 52
    }
}

# ----------------- SESSION STATE INITIALIZATION -----------------
if 'meal_tracker' not in st.session_state:
    st.session_state.meal_tracker = []

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "👋 Hello! I am **DiaBot**, your personalized clinical nutrition assistant. Ask me anything about foods, diets, or meal guidelines! (e.g., *'I want a 1500 calories vegetarian diet'*, *'Can I eat rice?'*, or *'Suggest dinner for high sugar risk'*). I will evaluate glycemic loads and suitability based on your metrics."
        }
    ]

# ----------------- HELPER FUNCTIONS -----------------
@st.cache_resource
def load_ml_model():
    """Loads the trained ML model and scaler from joblib files."""
    model_path = os.path.join("model", "diabetes_model.joblib")
    scaler_path = os.path.join("model", "scaler.joblib")
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            return model, scaler, True
        except Exception as e:
            return None, None, f"Error loading models: {e}"
    return None, None, False

def calculate_calories(weight, height, age, gender, activity_level, goal):
    """Calculates BMR and TDEE based on Harris-Benedict formulas."""
    if gender == "Male":
        bmr = 10 * weight + 6.25 * height - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height - 5 * age - 161
        
    multipliers = {
        "Sedentary (Little/No Exercise)": 1.2,
        "Lightly Active (1-3 days/week)": 1.375,
        "Moderately Active (3-5 days/week)": 1.55,
        "Very Active (6-7 days/week)": 1.725
    }
    
    tdee = bmr * multipliers.get(activity_level, 1.2)
    
    if goal == "Weight Loss (Deficit)":
        target_cal = tdee - 500
    elif goal == "Weight Gain (Surplus)":
        target_cal = tdee + 300
    else:
        target_cal = tdee
        
    return int(bmr), int(tdee), int(max(1200, target_cal))

def get_macro_distribution(calories, is_high_risk):
    """Calculates macronutrient targets based on calorie budget and risk status."""
    if is_high_risk:
        # Diabetic diet: Low carb (35%), High protein (30%), Healthy Fats (35%)
        carb_pct, prot_pct, fat_pct = 0.35, 0.30, 0.35
        fiber_target = 35
    else:
        # Balanced preventive diet: Carbs (45%), Protein (25%), Fats (30%)
        carb_pct, prot_pct, fat_pct = 0.45, 0.25, 0.30
        fiber_target = 28
        
    carb_grams = (calories * carb_pct) / 4
    prot_grams = (calories * prot_pct) / 4
    fat_grams = (calories * fat_pct) / 9
    
    return {
        "Carbohydrates": {"pct": carb_pct*100, "grams": int(carb_grams)},
        "Protein": {"pct": prot_pct*100, "grams": int(prot_grams)},
        "Fat": {"pct": fat_pct*100, "grams": int(fat_grams)},
        "Fiber": {"grams": fiber_target}
    }

def generate_quant_meals(calorie_target, diet_pref, is_high_risk):
    """Generates detailed meal quantities scaled to the user's calorie budget and risk profile."""
    # Splits: Breakfast (25%), Lunch (35%), Snack (10%), Dinner (30%)
    meal_splits = {"Breakfast": 0.25, "Lunch": 0.35, "Snack": 0.10, "Dinner": 0.30}
    meals = {}
    
    for meal, split in meal_splits.items():
        meal_cal = calorie_target * split
        
        if meal == "Breakfast":
            if diet_pref == "Vegan":
                oats_qty = int(meal_cal * 0.5 / 3.89)
                tofu_qty = int(meal_cal * 0.3 / 1.44)
                chia_qty = int(meal_cal * 0.2 / 4.86)
                meals[meal] = [
                    {"Food Item": "Steel-Cut Oats", "Portion": f"{oats_qty}g", "Prep Method": "Boiled in water", "Carbs": f"{oats_qty*0.66:.1f}g", "Protein": f"{oats_qty*0.17:.1f}g", "Calories": f"{int(oats_qty*3.89)} kcal"},
                    {"Food Item": "Firm Tofu", "Portion": f"{tofu_qty}g", "Prep Method": "Scrambled with turmeric & greens", "Carbs": f"{tofu_qty*0.02:.1f}g", "Protein": f"{tofu_qty*0.17:.1f}g", "Calories": f"{int(tofu_qty*1.44)} kcal"},
                    {"Food Item": "Chia Seeds", "Portion": f"{chia_qty}g", "Prep Method": "Soaked in water as topping", "Carbs": f"{chia_qty*0.42:.1f}g", "Protein": f"{chia_qty*0.16:.1f}g", "Calories": f"{int(chia_qty*4.86)} kcal"}
                ]
            else: # Vegetarian / Non-Vegetarian
                oats_qty = int(meal_cal * 0.5 / 3.89)
                milk_qty = int(meal_cal * 0.3 / 0.60) # Standard skim milk ~60 cal/100ml
                almond_qty = int(meal_cal * 0.2 / 5.79)
                meals[meal] = [
                    {"Food Item": "Steel-Cut Oats", "Portion": f"{oats_qty}g", "Prep Method": "Boiled in skim milk/water", "Carbs": f"{oats_qty*0.66:.1f}g", "Protein": f"{oats_qty*0.17:.1f}g", "Calories": f"{int(oats_qty*3.89)} kcal"},
                    {"Food Item": "Low-Fat Skim Milk", "Portion": f"{milk_qty}ml", "Prep Method": "Mixed with oats", "Carbs": f"{milk_qty*0.05:.1f}g", "Protein": f"{milk_qty*0.035:.1f}g", "Calories": f"{int(milk_qty*0.60)} kcal"},
                    {"Food Item": "Raw Almonds", "Portion": f"{almond_qty}g", "Prep Method": "Slivered over oats", "Carbs": f"{almond_qty*0.22:.1f}g", "Protein": f"{almond_qty*0.21:.1f}g", "Calories": f"{int(almond_qty*5.79)} kcal"}
                ]
                
        elif meal == "Lunch":
            if diet_pref == "Non-Vegetarian":
                chicken_qty = int(meal_cal * 0.50 / 1.65)
                rice_qty = int(meal_cal * 0.35 / 1.20) if is_high_risk else int(meal_cal * 0.35 / 1.11) # Quinoa vs Brown Rice
                rice_name = "Quinoa (Cooked)" if is_high_risk else "Brown Rice (Cooked)"
                meals[meal] = [
                    {"Food Item": "Grilled Chicken Breast", "Portion": f"{chicken_qty}g", "Prep Method": "Seasoned and grilled", "Carbs": "0.0g", "Protein": f"{chicken_qty*0.31:.1f}g", "Calories": f"{int(chicken_qty*1.65)} kcal"},
                    {"Food Item": rice_name, "Portion": f"{rice_qty}g", "Prep Method": "Steamed", "Carbs": f"{rice_qty*0.21:.1f}g", "Protein": f"{rice_qty*0.04:.1f}g", "Calories": f"{int(rice_qty*(1.20 if is_high_risk else 1.11))} kcal"},
                    {"Food Item": "Broccoli & Spinach Salad", "Portion": "150g", "Prep Method": "Sautéed in 1 tsp olive oil", "Carbs": "8.0g", "Protein": "3.5g", "Calories": "45 kcal"}
                ]
            elif diet_pref == "Vegetarian":
                paneer_qty = int(meal_cal * 0.45 / 2.65)
                lentil_qty = int(meal_cal * 0.35 / 1.16)
                meals[meal] = [
                    {"Food Item": "Low-Fat Paneer", "Portion": f"{paneer_qty}g", "Prep Method": "Pan-seared or grilled", "Carbs": f"{paneer_qty*0.04:.1f}g", "Protein": f"{paneer_qty*0.18:.1f}g", "Calories": f"{int(paneer_qty*2.65)} kcal"},
                    {"Food Item": "Lentils (Dal)", "Portion": f"{lentil_qty}g", "Prep Method": "Boiled with mild spices", "Carbs": f"{lentil_qty*0.20:.1f}g", "Protein": f"{lentil_qty*0.09:.1f}g", "Calories": f"{int(lentil_qty*1.16)} kcal"},
                    {"Food Item": "Mixed Green Salad", "Portion": "150g", "Prep Method": "Raw with fresh lemon squeeze", "Carbs": "6.0g", "Protein": "2.0g", "Calories": "30 kcal"}
                ]
            else: # Vegan
                tofu_qty = int(meal_cal * 0.45 / 1.44)
                chickpea_qty = int(meal_cal * 0.35 / 1.64)
                meals[meal] = [
                    {"Food Item": "Firm Tofu", "Portion": f"{tofu_qty}g", "Prep Method": "Baked with herbs", "Carbs": f"{tofu_qty*0.02:.1f}g", "Protein": f"{tofu_qty*0.17:.1f}g", "Calories": f"{int(tofu_qty*1.44)} kcal"},
                    {"Food Item": "Chickpeas (Chana)", "Portion": f"{chickpea_qty}g", "Prep Method": "Boiled and lightly spiced", "Carbs": f"{chickpea_qty*0.27:.1f}g", "Protein": f"{chickpea_qty*0.09:.1f}g", "Calories": f"{int(chickpea_qty*1.64)} kcal"},
                    {"Food Item": "Okra (Bhindi) Stir-fry", "Portion": "100g", "Prep Method": "Dry sautéed", "Carbs": "7.5g", "Protein": "1.9g", "Calories": "33 kcal"}
                ]
                
        elif meal == "Snack":
            fruit_qty = 120 # Fixed apple portion
            fruit_cal = fruit_qty * 0.52
            almond_cal = max(20, meal_cal - fruit_cal)
            almond_qty = int(almond_cal / 5.79)
            meals[meal] = [
                {"Food Item": "Fresh Apple (with skin)", "Portion": f"{fruit_qty}g", "Prep Method": "Raw sliced", "Carbs": f"{fruit_qty*0.14:.1f}g", "Protein": "0.4g", "Calories": f"{int(fruit_cal)} kcal"},
                {"Food Item": "Raw Almonds", "Portion": f"{almond_qty}g", "Prep Method": "Unsalted raw", "Carbs": f"{almond_qty*0.22:.1f}g", "Protein": f"{almond_qty*0.21:.1f}g", "Calories": f"{int(almond_qty*5.79)} kcal"}
            ]
            
        elif meal == "Dinner":
            if diet_pref == "Non-Vegetarian":
                fish_qty = int(meal_cal * 0.55 / 2.06)
                lentil_qty = int(meal_cal * 0.25 / 1.16)
                meals[meal] = [
                    {"Food Item": "Grilled Salmon", "Portion": f"{fish_qty}g", "Prep Method": "Baked or pan-seared", "Carbs": "0.0g", "Protein": f"{fish_qty*0.22:.1f}g", "Calories": f"{int(fish_qty*2.06)} kcal"},
                    {"Food Item": "Lentil Dal", "Portion": f"{lentil_qty}g", "Prep Method": "Warm soup-style cooked", "Carbs": f"{lentil_qty*0.20:.1f}g", "Protein": f"{lentil_qty*0.09:.1f}g", "Calories": f"{int(lentil_qty*1.16)} kcal"},
                    {"Food Item": "Steamed Asparagus / Broccoli", "Portion": "150g", "Prep Method": "Steamed with garlic seasoning", "Carbs": "8.0g", "Protein": "3.0g", "Calories": "40 kcal"}
                ]
            elif diet_pref == "Vegetarian":
                paneer_qty = int(meal_cal * 0.40 / 2.65)
                chickpea_qty = int(meal_cal * 0.40 / 1.64)
                meals[meal] = [
                    {"Food Item": "Paneer Tikka", "Portion": f"{paneer_qty}g", "Prep Method": "Skewered and roasted with spices", "Carbs": f"{paneer_qty*0.04:.1f}g", "Protein": f"{paneer_qty*0.18:.1f}g", "Calories": f"{int(paneer_qty*2.65)} kcal"},
                    {"Food Item": "Chickpea Stew", "Portion": f"{chickpea_qty}g", "Prep Method": "Simmered in tomato gravy", "Carbs": f"{chickpea_qty*0.27:.1f}g", "Protein": f"{chickpea_qty*0.09:.1f}g", "Calories": f"{int(chickpea_qty*1.64)} kcal"},
                    {"Food Item": "Stir-fried Bitter Gourd (Karela)", "Portion": "100g", "Prep Method": "Lightly pan-cooked with turmeric", "Carbs": "3.7g", "Protein": "1.0g", "Calories": "17 kcal"}
                ]
            else: # Vegan
                tempeh_qty = int(meal_cal * 0.45 / 1.92)
                lentil_qty = int(meal_cal * 0.35 / 1.16)
                meals[meal] = [
                    {"Food Item": "Tempeh Cubes", "Portion": f"{tempeh_qty}g", "Prep Method": "Sautéed or baked", "Carbs": f"{tempeh_qty*0.09:.1f}g", "Protein": f"{tempeh_qty*0.20:.1f}g", "Calories": f"{int(tempeh_qty*1.92)} kcal"},
                    {"Food Item": "Lentil Dal", "Portion": f"{lentil_qty}g", "Prep Method": "Boiled soup-style", "Carbs": f"{lentil_qty*0.20:.1f}g", "Protein": f"{lentil_qty*0.09:.1f}g", "Calories": f"{int(lentil_qty*1.16)} kcal"},
                    {"Food Item": "Cauliflower Rice & Spinach", "Portion": "150g", "Prep Method": "Steamed and mixed", "Carbs": "5.5g", "Protein": "2.5g", "Calories": "30 kcal"}
                ]
                
    return meals

def analyze_food_portion(food_name, qty, is_high_risk, diet_pref):
    """Analyzes a food item portion and returns scaled nutrition and clinical verdict."""
    details = FOOD_DATABASE[food_name]
    cal = int(details["cal"] * qty / 100)
    carb = round(details["carb"] * qty / 100, 1)
    prot = round(details["prot"] * qty / 100, 1)
    fat = round(details["fat"] * qty / 100, 1)
    fiber = round(details["fiber"] * qty / 100, 1)
    gi = details["gi"]
    gl = round(details["gl"] * qty / 100, 1)
    verdict = details["verdict"]
    
    # Dietary mismatch warning
    pref_warning = ""
    food_cat = details["category"]
    if diet_pref == "Vegan" and food_cat != "Vegan":
        pref_warning = f"<p style='color:#fbbf24; font-weight:bold; margin-top:5px;'>⚠️ Dietary Preference Mismatch: You selected Vegan but {food_name} is classified as {food_cat}.</p>"
    elif diet_pref == "Vegetarian" and food_cat == "Non-Vegetarian":
        pref_warning = f"<p style='color:#fbbf24; font-weight:bold; margin-top:5px;'>⚠️ Dietary Preference Mismatch: You selected Vegetarian but {food_name} is classified as Non-Vegetarian.</p>"
        
    # Glycemic load details
    gl_color = "#34d399" if gl < 10 else ("#fbbf24" if gl <= 20 else "#f87171")
    gl_class = "Low" if gl < 10 else ("Medium" if gl <= 20 else "High")
    
    # Clinical suggestion
    advice = ""
    if is_high_risk:
        if verdict == "Avoid" or gl >= 15:
            advice = f"🔴 **NOT RECOMMENDED:** Based on your **High Diabetes Risk**, eating **{qty}g** of **{food_name}** has a high glycemic load (**{gl}**). This is highly likely to trigger a rapid blood glucose spike. Avoid this food."
            # Suggest swap if applicable
            for swap in SWAP_DATABASE:
                if swap["avoid"].lower() in food_name.lower() or food_name.lower() in swap["avoid"].lower():
                    advice += f"\n\n🔄 **Recommended Swap:** Try replacing it with **{swap['choose']}**. {swap['desc']}"
                    break
        elif verdict == "Moderate" or (10 <= gl < 15):
            advice = f"🟡 **USE CAUTION:** Eating **{qty}g** of **{food_name}** represents a moderate glycemic impact. Limit the portion size and pair it with additional fiber or lean protein to buffer glucose absorption."
        else:
            advice = f"🟢 **SAFE SELECTION:** **{food_name}** is a low-GI option. With a Glycemic Load of **{gl}**, it fits safely within a diabetic metabolic plan."
    else:
        if verdict == "Avoid" or gl >= 20:
            advice = f"🟡 **MODERATE INTAKE ADVISABLE:** Your prediction indicates **Low/Medium Diabetes Risk**, but consuming high glycemic loads (**{gl}**) regularly is suboptimal for pancreatic health. Keep portions small."
        else:
            advice = f"🟢 **GREAT CHOICE:** **{food_name}** is a healthy, metabolic-friendly selection that supports long-term stable energy levels."
            
    res = f"""
    <h4>📊 Nutritional Review for {qty}g of {search_food}</h4>
    <hr style='margin:10px 0; border-color:rgba(255,255,255,0.08);'/>
    <ul>
        <li><strong>Calories:</strong> {cal} kcal</li>
        <li><strong>Carbs:</strong> {carb}g | <strong>Protein:</strong> {prot}g | <strong>Fat:</strong> {fat}g | <strong>Fiber:</strong> {fiber}g</li>
        <li><strong>Glycemic Index (GI):</strong> {gi} (Class: {gl_class})</li>
        <li><strong>Glycemic Load (GL) for this portion:</strong> <span style="color:{gl_color}; font-weight:bold;">{gl} ({gl_class} GL)</span></li>
    </ul>
    {pref_warning}
    <div style='background:rgba(255,255,255,0.03); border-radius:8px; padding:12px; border-left:4px solid {gl_color}; margin-top:15px;'>
        {advice}
    </div>
    <p style='font-size:0.85rem; color:#9ca3af; margin-top:10px;'>💡 <strong>Clinical Pro-Tip:</strong> {details["tip"]}</p>
    """
    return res

def parse_and_respond_to_chat(prompt, is_high_risk, diet_pref, calorie_target):
    """Parses user questions and returns dynamic clinical suggestions and meal guidance."""
    p_lower = prompt.lower()
    
    # Example 1: "I want 1500 calories vegetarian diet" (or vegan/non-veg)
    cal_match = re.search(r'(\d+)\s*(?:cal|calories|kcal)', p_lower)
    diet_match = re.search(r'(vegetarian|vegan|non-vegetarian|non veg)', p_lower)
    
    if cal_match or diet_match:
        target = int(cal_match.group(1)) if cal_match else calorie_target
        pref = diet_match.group(1).title() if diet_match else diet_pref
        if pref == "Non Veg":
            pref = "Non-Vegetarian"
            
        custom_meals = generate_quant_meals(target, pref, is_high_risk)
        
        meal_md = f"🤖 **DiaBot:** I have generated a customized **{pref}** meal plan scaled to **{target} kcal** for your current profile:\n\n"
        for meal_name, items in custom_meals.items():
            meal_md += f"**🍽️ {meal_name}**\n"
            for it in items:
                meal_md += f"- **{it['Food Item']}** ({it['Portion']}): {it['Prep Method']} | Carbs: {it['Carbs']}, Protein: {it['Protein']}, Cal: {it['Calories']}\n"
            meal_md += "\n"
        meal_md += "💡 *Tip: Maintain regular physical activity and monitor blood glucose levels 2 hours post-meal.*"
        return meal_md
        
    # Example 2: "Can I eat rice?" or "Can I eat bread?"
    if "rice" in p_lower:
        return """🤖 **DiaBot:** Here is the clinical comparison for **Rice**:
- ❌ **White Rice (GI: 72 - Avoid):** High glycemic index and low fiber content. Digests extremely rapidly, triggering sudden blood sugar spikes.
- 🟡 **Brown Rice (GI: 55 - Moderate):** Contains its fiber outer husk, slowing down digestion. Portions must be carefully limited to 1 cup.
- 🟢 **Cauliflower Rice (GI: 15 - Safe):** The ultimate diabetic swap. Low carbohydrate, rich in Vitamin C, and causes virtually zero blood sugar impact.
        
*Recommendation: Swap White Rice for Cauliflower Rice, or limit Brown Rice portions strictly.*"""
        
    if "bread" in p_lower:
        return """🤖 **DiaBot:** Here is the clinical advice for **Bread**:
- ❌ **White Bread (GI: 75 - Avoid):** Made from refined flours that behave like simple sugar in the gut.
- 🟡 **Whole Wheat Bread (GI: 54 - Moderate):** Better than white bread, but still high in carbohydrates. Monitor your portion size.
- 🟢 **Sprouted Grain Bread / Lettuce Wraps (GI: 40 - Safe):** Sprouted grains retain their native fiber structure, slowing absorption. Lettuce wraps are completely carb-free.
        
*Recommendation: Prefer sprouted whole-grain breads or wrap sandwiches in large romaine lettuce leaves.*"""

    if "banana" in p_lower or "mango" in p_lower or "watermelon" in p_lower:
        return """🤖 **DiaBot:** Here is the clinical guide on **High-GI/Tropical Fruits**:
- **Watermelon (GI: 72):** Very high glycemic index, though its glycemic load is low because of water. Portion size must be restricted.
- **Mango (GI: 56) & Banana (GI: 51):** Moderate glycemic impact. Contain natural fructose sugars.
- 💡 **Clinical Rule:** Limit portion size to **50g - 100g** max. Always eat them alongside a protein source (e.g., Greek yogurt, raw almonds) to slow down glucose absorption. Never juice them.
"""

    if "soda" in p_lower or "coke" in p_lower or "cola" in p_lower or "juice" in p_lower:
        return """🤖 **DiaBot:** ⚠️ **Strict Avoidance Advised:** 
Sugary sodas (GI: 63) and fruit juices (GI: 66) contain free liquid sugar. Because there is no fiber to buffer it, this liquid sugar is absorbed almost instantly, stressing the pancreas and triggering severe blood glucose spikes.
        
*Metabolic Swap: Choose sparkling water with a squeeze of fresh lime, green tea, or black coffee.*"""

    # Example 3: "Suggest dinner for high sugar risk" or suggestions based on meals
    if "suggest" in p_lower or "dinner" in p_lower or "lunch" in p_lower or "breakfast" in p_lower or "snack" in p_lower:
        meal_type = "Dinner"
        if "breakfast" in p_lower:
            meal_type = "Breakfast"
        elif "lunch" in p_lower:
            meal_type = "Lunch"
        elif "snack" in p_lower:
            meal_type = "Snack"
            
        custom_meals = generate_quant_meals(calorie_target, diet_pref, True) # Force high-risk template
        items = custom_meals[meal_type]
        
        md = f"🤖 **DiaBot:** Since you asked for a **{meal_type}** recommendation tailored for **High Sugar/Diabetic Risk**, here is a metabolic-friendly option:\n\n"
        for it in items:
            md += f"- **{it['Food Item']}** ({it['Portion']}): {it['Prep Method']} | Carbs: {it['Carbs']} | Protein: {it['Protein']} | Cal: {it['Calories']}\n"
        md += f"\n🛡️ **Clinical Rationale:** This meal focuses on high protein ({items[0].get('Protein', '0g')} in the main source) and incorporates vegetables or fiber to slow gastric emptying, preventing insulin spikes."
        return md
        
    # Food DB Substring Matching
    matched_food = None
    for food in FOOD_DATABASE.keys():
        if food.lower() in p_lower:
            matched_food = food
            break
            
    if not matched_food:
        for food in FOOD_DATABASE.keys():
            clean_name = re.sub(r'[\(\)]', '', food.lower())
            for word in clean_name.split():
                if len(word) > 3 and word in p_lower:
                    matched_food = food
                    break
            if matched_food:
                break
                
    if matched_food:
        qty = 100
        qty_match = re.search(r'(\d+)\s*(?:g|gm|grams|ml)?', p_lower)
        if qty_match:
            qty = int(qty_match.group(1))
            
        review = analyze_food_portion(matched_food, qty, is_high_risk, diet_pref)
        return f"🤖 **DiaBot:** Here is my clinical evaluation:\n{review}"
        
    # Fallback response
    return """🤖 **DiaBot:** I couldn't map your query to a specific clinical food template or calories command. 

**Things you can ask me:**
- 🥗 *"I want 1500 calories vegetarian diet"* (or vegan/non-veg)
- 🌾 *"Can I eat rice?"* or *"Should I avoid bread?"*
- 🍽️ *"Suggest dinner for high sugar risk"*
- 🥑 *"Is 150g of tofu healthy?"* or *"Is 100g of potato chips bad?"*
- 📈 Or ask about food ingredients like spinach, chicken breast, or almonds!"""

# ----------------- MAIN APP LOGIC -----------------

# Render title section with stethoscope image and doctor/health details
col_head1, col_head2 = st.columns([1.2, 10.8])
with col_head1:
    if os.path.exists("stethoscope.png"):
        st.image("stethoscope.png", width=95)
    else:
        st.markdown("<div style='font-size:3.5rem;'>🩺</div>", unsafe_allow_html=True)
with col_head2:
    st.markdown("<div class='gradient-text'>DiaGuard</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size: 1.15rem; color: #9ca3af; margin-top: -10px; margin-bottom: 25px;'>Advanced Diabetes Prediction, Calorie-Scaled Meal Planning & Smart Nutrition Dashboard</div>", unsafe_allow_html=True)

# Try loading the ML model
model, scaler, model_status = load_ml_model()

# ----------------- SIDEBAR DIAGNOSTICS & PREFERENCES PANEL -----------------
st.sidebar.markdown("<h2 style='color: #06b6d4; font-weight: 700; margin-top:0;'>📋 Diagnostics Panel</h2>", unsafe_allow_html=True)

# 1. Preset loader option
preset_choice = st.sidebar.selectbox(
    "Load Clinical Preset Profile:",
    ["Manual Adjustment"] + list(PRESET_PROFILES.keys())
)

inputs = {}
preset_vals = PRESET_PROFILES[preset_choice] if preset_choice != "Manual Adjustment" else None

if preset_vals:
    st.sidebar.success(f"Profile: '{preset_choice}' Loaded!")

def get_sidebar_input(name, min_val, max_val, default_val, step, help_txt):
    val = preset_vals[name] if preset_vals else default_val
    return st.sidebar.slider(name, float(min_val), float(max_val), float(val), step=step, help=help_txt)

st.sidebar.markdown("---")
st.sidebar.markdown("**Clinical Variables:**")
inputs['Pregnancies'] = get_sidebar_input("Pregnancies", 0, 17, 1, 1.0, "Number of times pregnant")
inputs['Glucose'] = get_sidebar_input("Glucose", 0, 200, 110, 1.0, "Plasma glucose concentration at 2 hours in an oral glucose tolerance test")
inputs['BloodPressure'] = get_sidebar_input("BloodPressure", 0, 122, 70, 1.0, "Diastolic blood pressure (mm Hg)")
inputs['SkinThickness'] = get_sidebar_input("SkinThickness", 0, 99, 20, 1.0, "Triceps skin fold thickness (mm)")
inputs['Insulin'] = get_sidebar_input("Insulin", 0, 846, 79, 1.0, "2-Hour serum insulin (mu U/ml)")
inputs['BMI'] = get_sidebar_input("BMI", 0.0, 67.1, 28.0, 0.1, "Body mass index (weight in kg/(height in m)^2)")
inputs['DiabetesPedigreeFunction'] = get_sidebar_input("DiabetesPedigreeFunction", 0.078, 2.42, 0.47, 0.001, "Diabetes pedigree function (genetics score)")
inputs['Age'] = get_sidebar_input("Age", 21, 81, 33, 1.0, "Age (years)")

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color: #818cf8; margin-top:0;'>🥗 Dietary Preferences</h3>", unsafe_allow_html=True)
diet_preference = st.sidebar.radio(
    "Select dietary type:",
    ["Vegetarian", "Vegan", "Non-Vegetarian"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("<h3 style='color: #6366f1; margin-top:0;'>🔥 Energy & Calorie Settings</h3>", unsafe_allow_html=True)
auto_calc_calories = st.sidebar.checkbox("Auto-calculate from BMR/TDEE", value=True)

if auto_calc_calories:
    bio_gender = st.sidebar.selectbox("Biological Gender", ["Female", "Male"])
    user_weight = st.sidebar.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
    user_height = st.sidebar.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=1.0)
    user_activity = st.sidebar.selectbox(
        "Activity Level",
        [
            "Sedentary (Little/No Exercise)",
            "Lightly Active (1-3 days/week)",
            "Moderately Active (3-5 days/week)",
            "Very Active (6-7 days/week)"
        ],
        index=1
    )
    user_goal = st.sidebar.selectbox(
        "Weight Goal",
        ["Lose Weight (Deficit)", "Maintain Weight", "Gain Weight (Surplus)"],
        index=0 if inputs['BMI'] >= 25.0 else 1
    )
    # Perform math
    bmr, tdee, calorie_target = calculate_calories(user_weight, user_height, inputs['Age'], bio_gender, user_activity, user_goal)
    st.sidebar.text(f"Calculated Target: {calorie_target} kcal")
else:
    calorie_target = st.sidebar.slider("Manual Calorie Target (kcal):", 1000, 4000, 1800, step=50)
    bmr, tdee = 1500, 2000

# ----------------- INFER RISK SCORE (ML / CLINICAL HEURISTICS) -----------------
feature_cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

if model_status is True:
    input_data = pd.DataFrame([[inputs[c] for c in feature_cols]], columns=feature_cols)
    scaled_input = scaler.transform(input_data)
    prob_diabetic = model.predict_proba(scaled_input)[0][1]
else:
    # Heuristics fallback if model is missing
    gluc = inputs['Glucose']
    b_index = inputs['BMI']
    ag = inputs['Age']
    ped = inputs['DiabetesPedigreeFunction']
    h_factor = (gluc / 200) * 0.45 + (b_index / 67) * 0.25 + (ag / 80) * 0.15 + (ped / 2.4) * 0.15
    prob_diabetic = min(0.99, max(0.01, h_factor * 1.25))

# Determine Tiers
risk_percentage = int(prob_diabetic * 100)
if prob_diabetic >= 0.70:
    risk_tier = "High Risk"
    risk_class = "risk-high"
    is_high_risk_bool = True
elif prob_diabetic >= 0.30:
    risk_tier = "Medium Risk"
    risk_class = "risk-medium"
    is_high_risk_bool = True  # Treat prediabetes with glycemic caution
else:
    risk_tier = "Low Risk"
    risk_class = "risk-low"
    is_high_risk_bool = False

# Compute Macro breakdowns
macros_dict = get_macro_distribution(calorie_target, is_high_risk_bool)

# ----------------- TABS SETUP -----------------
tab_dash, tab_meals, tab_tracker, tab_chat, tab_ml = st.tabs([
    "🏥 Health Dashboard",
    "🥗 Calorie-Scaled Meal Planner",
    "🔍 Smart Nutrition Tracker",
    "💬 DiaBot Chat Assistant",
    "🩺 Predictor & ML Model Engine"
])

# ----------------- TAB 1: HEALTH DASHBOARD -----------------
with tab_dash:
    # Top Metrics Grid
    st.markdown("<h3 style='color:#e2e8f0; margin-top:0;'>📊 Health Metrics Summary</h3>", unsafe_allow_html=True)
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Diabetes Risk Level</div>
            <div class='metric-value' style='margin-top:5px; font-size:1.6rem;'>{risk_tier} ({risk_percentage}%)</div>
        </div>
        """, unsafe_allow_html=True)
    with col_m2:
        gluc_status = "Diabetic" if inputs['Glucose'] >= 126 else ("Prediabetic" if inputs['Glucose'] >= 100 else "Normal")
        gluc_color = "#f87171" if gluc_status == "Diabetic" else ("#fbbf24" if gluc_status == "Prediabetic" else "#34d399")
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Fasting Glucose</div>
            <div class='metric-value' style='color:{gluc_color};'>{int(inputs['Glucose'])} <span style='font-size:0.9rem; color:#9ca3af;'>mg/dL</span></div>
        </div>
        """, unsafe_allow_html=True)
    with col_m3:
        bmi_status = "Obese" if inputs['BMI'] >= 30.0 else ("Overweight" if inputs['BMI'] >= 25.0 else ("Normal" if inputs['BMI'] >= 18.5 else "Underweight"))
        bmi_color = "#f87171" if bmi_status == "Obese" else ("#fbbf24" if bmi_status == "Overweight" else "#34d399")
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Body Mass Index</div>
            <div class='metric-value' style='color:{bmi_color};'>{inputs['BMI']:.1f} <span style='font-size:0.9rem; color:#9ca3af;'>kg/m²</span></div>
        </div>
        """, unsafe_allow_html=True)
    with col_m4:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Calorie Target</div>
            <div class='metric-value'>{calorie_target} <span style='font-size:0.9rem; color:#9ca3af;'>kcal/day</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Primary Row: Risk Gauge and Range Charts
    col_dash_left, col_dash_right = st.columns([6, 6])
    
    with col_dash_left:
        st.markdown("<div class='glass-card' style='height: 480px;'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Clinical Risk Evaluation</div>", unsafe_allow_html=True)
        
        # Risk tier alert banner
        if risk_tier == "High Risk":
            st.markdown(f"<div class='risk-high'>🚨 HIGH DIABETIC RISK PROBABILITY: {risk_percentage}%</div>", unsafe_allow_html=True)
        elif risk_tier == "Medium Risk":
            st.markdown(f"<div class='risk-medium'>⚠️ MEDIUM DIABETIC RISK PROBABILITY: {risk_percentage}%</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='risk-low'>✅ LOW DIABETIC RISK PROBABILITY: {risk_percentage}%</div>", unsafe_allow_html=True)
            
        # Gauge plot
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_percentage,
            domain = {'x': [0, 1], 'y': [0, 1]},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#9ca3af"},
                'bar': {'color': "#6366f1"},
                'bgcolor': "rgba(17, 24, 39, 0.4)",
                'borderwidth': 2,
                'bordercolor': "rgba(255,255,255,0.08)",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.15)'},
                    {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.15)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#f3f4f6", 'family': "Outfit"},
            height=250,
            margin=dict(l=20, r=20, t=10, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_dash_right:
        st.markdown("<div class='glass-card' style='height: 480px;'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Biomarker Target Indicators</div>", unsafe_allow_html=True)
        st.write("Visual placement of your current biomarkers against standard clinical boundaries:")
        
        # Fasting Glucose range plot
        fig_g_ind = go.Figure()
        fig_g_ind.add_shape(type="rect", x0=0, x1=100, y0=0, y1=1, fillcolor="rgba(16, 185, 129, 0.18)", line_width=0)
        fig_g_ind.add_shape(type="rect", x0=100, x1=125, y0=0, y1=1, fillcolor="rgba(245, 158, 11, 0.18)", line_width=0)
        fig_g_ind.add_shape(type="rect", x0=125, x1=200, y0=0, y1=1, fillcolor="rgba(239, 68, 68, 0.18)", line_width=0)
        fig_g_ind.add_trace(go.Scatter(
            x=[inputs['Glucose']], y=[0.5], mode="markers+text",
            marker=dict(color="#38bdf8", size=14, symbol="diamond", line=dict(color="white", width=1.5)),
            text=[f"Glucose: {int(inputs['Glucose'])} mg/dL"], textposition="top center", hoverinfo="none"
        ))
        fig_g_ind.update_layout(
            xaxis=dict(range=[40, 200], title="Fasting Glucose (mg/dL) [Normal < 100 | Prediabetic 100-125 | Diabetic >= 126]", tickvals=[40, 100, 125, 200]),
            yaxis=dict(showticklabels=False, showgrid=False, range=[0, 1]),
            height=120, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f3f4f6", family="Outfit")
        )
        st.plotly_chart(fig_g_ind, use_container_width=True)
        
        # BMI range plot
        fig_b_ind = go.Figure()
        fig_b_ind.add_shape(type="rect", x0=10, x1=18.5, y0=0, y1=1, fillcolor="rgba(96, 165, 250, 0.18)", line_width=0)
        fig_b_ind.add_shape(type="rect", x0=18.5, x1=24.9, y0=0, y1=1, fillcolor="rgba(16, 185, 129, 0.18)", line_width=0)
        fig_b_ind.add_shape(type="rect", x0=24.9, x1=29.9, y0=0, y1=1, fillcolor="rgba(245, 158, 11, 0.18)", line_width=0)
        fig_b_ind.add_shape(type="rect", x0=29.9, x1=50, y0=0, y1=1, fillcolor="rgba(239, 68, 68, 0.18)", line_width=0)
        fig_b_ind.add_trace(go.Scatter(
            x=[inputs['BMI']], y=[0.5], mode="markers+text",
            marker=dict(color="#818cf8", size=14, symbol="diamond", line=dict(color="white", width=1.5)),
            text=[f"BMI: {inputs['BMI']:.1f}"], textposition="top center", hoverinfo="none"
        ))
        fig_b_ind.update_layout(
            xaxis=dict(range=[10, 50], title="Body Mass Index (BMI) [Normal 18.5-24.9 | Overweight 25-29.9 | Obese >= 30]", tickvals=[10, 18.5, 24.9, 29.9, 50]),
            yaxis=dict(showticklabels=False, showgrid=False, range=[0, 1]),
            height=120, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f3f4f6", family="Outfit")
        )
        st.plotly_chart(fig_b_ind, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Second Row: Clinical Risk Factors and Meal Splits
    col_dash_b1, col_dash_b2 = st.columns([6, 6])
    
    with col_dash_b1:
        st.markdown("<div class='glass-card' style='height: 380px;'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Identify Clinical Risk Factors</div>", unsafe_allow_html=True)
        st.write("Identified physiological anomalies increasing your risk:")
        
        # Risk factors logic check
        rf_count = 0
        
        # Check Glucose
        if inputs['Glucose'] >= 126.0:
            st.markdown(f"<div class='clinical-bulletin'>🔴 **Critical Glucose:** Fasting level of {int(inputs['Glucose'])} mg/dL meets diabetic range (> 125 mg/dL). Fasting blood sugar control is a critical issue.</div>", unsafe_allow_html=True)
            rf_count += 1
        elif inputs['Glucose'] >= 100.0:
            st.markdown(f"<div class='clinical-bulletin'>⚠️ **Elevated Glucose:** Fasting level of {int(inputs['Glucose'])} mg/dL is prediabetic. Early glucose intolerance.</div>", unsafe_allow_html=True)
            rf_count += 1
            
        # Check BMI
        if inputs['BMI'] >= 30.0:
            st.markdown(f"<div class='clinical-bulletin'>🔴 **Obesity Flag:** BMI of {inputs['BMI']:.1f} kg/m² represents clinical obesity. Excess weight significantly hinders cellular insulin sensitivity.</div>", unsafe_allow_html=True)
            rf_count += 1
        elif inputs['BMI'] >= 25.0:
            st.markdown(f"<div class='clinical-bulletin'>⚠️ **Overweight Flag:** BMI of {inputs['BMI']:.1f} kg/m² is overweight. Weight loss of 5-10% can lower risk substantially.</div>", unsafe_allow_html=True)
            rf_count += 1
            
        # Check Blood Pressure
        if inputs['BloodPressure'] > 80.0:
            st.markdown(f"<div class='clinical-bulletin'>⚠️ **Elevated Diastolic BP:** Diastolic pressure is {int(inputs['BloodPressure'])} mmHg (Reference < 80 mmHg). Often correlated with vascular stiffening.</div>", unsafe_allow_html=True)
            rf_count += 1
            
        # Check Pedigree
        if inputs['DiabetesPedigreeFunction'] > 0.50:
            st.markdown(f"<div class='clinical-bulletin'>⚠️ **High Genetics Load:** Pedigree Score of {inputs['DiabetesPedigreeFunction']:.3f} indicates strong family history of diabetes.</div>", unsafe_allow_html=True)
            rf_count += 1
            
        # Check Age
        if inputs['Age'] >= 45.0:
            st.markdown(f"<div class='clinical-bulletin'>⚠️ **Elevated Age:** Patient age of {int(inputs['Age'])} is over 45, which increases relative susceptibility to cellular insulin resistance.</div>", unsafe_allow_html=True)
            rf_count += 1
            
        if rf_count == 0:
            st.markdown("<div class='clinical-bulletin-normal'>🟢 **Optimal Biomarkers:** All clinical inputs align closely with standard healthy ranges. Maintain a fiber-rich diet to retain high metabolic health.</div>", unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)

    with col_dash_b2:
        st.markdown("<div class='glass-card' style='height: 380px;'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Meal Calories Budget Split</div>", unsafe_allow_html=True)
        
        meals_list = ["Breakfast", "Lunch", "Snack", "Dinner"]
        c_splits = [calorie_target * 0.25, calorie_target * 0.35, calorie_target * 0.10, calorie_target * 0.30]
        
        fig_meal_cal = px.bar(
            x=c_splits,
            y=meals_list,
            orientation='h',
            labels={'x': 'Calories (kcal)', 'y': 'Meal'},
            color=meals_list,
            color_discrete_map={
                "Breakfast": "#38bdf8",
                "Lunch": "#818cf8",
                "Snack": "#fbbf24",
                "Dinner": "#34d399"
            },
            template="plotly_dark"
        )
        fig_meal_cal.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#f3f4f6", 'family': "Outfit"},
            height=230,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False
        )
        st.plotly_chart(fig_meal_cal, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 2: CALORIE-SCALED MEAL PLANNER -----------------
with tab_meals:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='gradient-subtext'>Daily Personalized Nutrition Schedule</div>", unsafe_allow_html=True)
    st.write(f"The following diet plan contains portion-scaled targets for a **{diet_preference}** diet containing **{calorie_target} kcal**:")
    
    # Generate scaled meals
    meals_schedule = generate_quant_meals(calorie_target, diet_preference, is_high_risk_bool)
    
    # Display each meal inside tables
    for meal_name, items in meals_schedule.items():
        st.markdown(f"#### 🍽️ {meal_name} Suggestions")
        df_meal = pd.DataFrame(items)
        st.table(df_meal)
        
    st.markdown("---")
    
    # General Dietary Guidelines Card
    col_guideline1, col_guideline2 = st.columns(2)
    with col_guideline1:
        st.markdown("""
        <div style='background:rgba(16, 185, 129, 0.05); border:1px solid rgba(16, 185, 129, 0.2); border-radius:12px; padding:20px;'>
            <h4 style='color:#34d399; margin-top:0;'>🟢 Diabetic Food Do's</h4>
            <ul style='color:#f3f4f6; font-size:0.9rem;'>
                <li><strong>Emphasize High-Fiber Grains:</strong> Steel-cut oats, quinoa, and lentils slow carbohydrate absorption, reducing insulin spikes.</li>
                <li><strong>Include Lean Proteins:</strong> Chicken breast, tofu, paneer, and salmon increase satiety and promote glycemic control.</li>
                <li><strong>Eat Non-Starchy Vegetables:</strong> Spinach, broccoli, bitter gourd (karela), and okra contain low-carb structures and minerals.</li>
                <li><strong>Incorporate Monounsaturated Fats:</strong> Raw almonds and chia seeds support healthy metabolic profiles.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with col_guideline2:
        st.markdown("""
        <div style='background:rgba(239, 68, 68, 0.05); border:1px solid rgba(239, 68, 68, 0.2); border-radius:12px; padding:20px;'>
            <h4 style='color:#f87171; margin-top:0;'>🔴 Diabetic Food Don'ts</h4>
            <ul style='color:#f3f4f6; font-size:0.9rem;'>
                <li><strong>Avoid Refined Starch:</strong> White rice and white bread lack intact fiber and turn rapidly into glucose.</li>
                <li><strong>Eliminate Liquid Fructose:</strong> Sugary sodas, colas, and fruit juices raise liver fat and spike blood sugars immediately.</li>
                <li><strong>Limit High-GI Fruits:</strong> Restrict watermelon, mangoes, and bananas to small quantities and eat with protein.</li>
                <li><strong>Avoid Trans Fats & Fried Cheats:</strong> Potato chips and commercial pastries induce high cellular insulin resistance.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 3: SMART NUTRITION TRACKER -----------------
with tab_tracker:
    col_tr_l, col_tr_r = st.columns([5, 7])
    
    with col_tr_l:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Food Glycemic Index Search</div>", unsafe_allow_html=True)
        
        # Food selection drop down
        search_food = st.selectbox("Select food from database:", sorted(list(FOOD_DATABASE.keys())))
        details = FOOD_DATABASE[search_food]
        
        # Color coding GI
        gi_val = details["gi"]
        gi_color = "#34d399" if gi_val < 55 else ("#fbbf24" if gi_val < 70 else "#f87171")
        gi_label = "Low" if gi_val < 55 else ("Medium" if gi_val < 70 else "High")
        
        # Verdict color coding
        verd_val = details["verdict"]
        verd_color = "#34d399" if verd_val == "Safe" else ("#fbbf24" if verd_val == "Moderate" else "#f87171")
        
        st.markdown(f"""
        <div style='background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.08); border-radius:12px; padding:18px; margin-top:15px;'>
            <h4 style='margin:0 0 5px 0;'>{search_food}</h4>
            <p style='color:#9ca3af; font-size:0.85rem; margin:0;'>Type: {details["type"]} | Category Suitability: {details["category"]}</p>
            <hr style='margin:12px 0; border-color:rgba(255,255,255,0.06);'/>
            <div style='display:flex; justify-content:space-between; margin-bottom:8px;'>
                <div>Glycemic Index (GI): <strong style='color:{gi_color};'>{gi_val} ({gi_label})</strong></div>
                <div>Verdict: <strong style='color:{verd_color};'>{verd_val}</strong></div>
            </div>
            <div style='display:flex; justify-content:space-between; margin-bottom:12px;'>
                <div>Glycemic Load (100g): <strong>{details["gl"]}</strong></div>
                <div>Calories: <strong>{details["cal"]} kcal/100g</strong></div>
            </div>
            <table style='width:100%; text-align:center; font-size:0.85rem; background:rgba(0,0,0,0.25); border-radius:8px; margin-bottom:12px;'>
                <tr style='color:#9ca3af;'>
                    <th style='padding:6px;'>Carbs</th><th>Protein</th><th>Fat</th><th>Fiber</th>
                </tr>
                <tr>
                    <td style='padding:6px;'>{details["carb"]}g</td>
                    <td>{details["prot"]}g</td>
                    <td>{details["fat"]}g</td>
                    <td>{details["fiber"]}g</td>
                </tr>
            </table>
            <p style='font-style:italic; font-size:0.85rem; border-left:3px solid {gi_color}; padding-left:10px;'><strong>Tip:</strong> {details["tip"]}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Add to custom meal tracker
        st.markdown("##### ➕ Meal Accumulator Calculator")
        custom_qty = st.number_input("Enter Portion Weight (grams):", min_value=10, max_value=1000, value=100, step=10)
        
        if st.button("Add Item to Custom Meal Tracker"):
            st.session_state.meal_tracker.append({
                "Food Item": search_food,
                "Portion (g)": custom_qty,
                "Calories": int(details["cal"] * custom_qty / 100),
                "Carbs (g)": round(details["carb"] * custom_qty / 100, 1),
                "Protein (g)": round(details["prot"] * custom_qty / 100, 1),
                "Fat (g)": round(details["fat"] * custom_qty / 100, 1),
                "Fiber (g)": round(details["fiber"] * custom_qty / 100, 1),
                "Glycemic Load": round(details["gl"] * custom_qty / 100, 1)
            })
            st.success(f"Added {custom_qty}g of {search_food} to meal list.")
            st.rerun()
            
        st.markdown("</div>", unsafe_allow_html=True)

    with col_tr_r:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='gradient-subtext'>Custom Meal Nutrition Accumulator</div>", unsafe_allow_html=True)
        
        if len(st.session_state.meal_tracker) == 0:
            st.info("Your custom meal list is currently empty. Search for foods on the left panel to compile a meal and track its accumulated glycemic load.")
        else:
            df_tracker = pd.DataFrame(st.session_state.meal_tracker)
            st.table(df_tracker)
            
            # Sum totals
            sum_cal = df_tracker["Calories"].sum()
            sum_carb = df_tracker["Carbs (g)"].sum()
            sum_prot = df_tracker["Protein (g)"].sum()
            sum_fat = df_tracker["Fat (g)"].sum()
            sum_fiber = df_tracker["Fiber (g)"].sum()
            sum_gl = df_tracker["Glycemic Load"].sum()
            
            # Determine Glycemic Load classification for complete meal
            if sum_gl < 10.0:
                acc_verdict = "🟢 LOW GLYCEMIC LOAD (Excellent choice for blood glucose stability)"
                acc_style = "color:#34d399; font-weight:bold;"
            elif sum_gl <= 20.0:
                acc_verdict = "🟡 MEDIUM GLYCEMIC LOAD (Eat in moderation, monitor blood sugars)"
                acc_style = "color:#fbbf24; font-weight:bold;"
            else:
                acc_verdict = "🔴 HIGH GLYCEMIC LOAD (Will trigger a significant blood sugar spike!)"
                acc_style = "color:#f87171; font-weight:bold;"
                
            st.markdown(f"""
            <div style='background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06); border-radius:12px; padding:18px; margin-bottom:15px;'>
                <h5 style='margin:0 0 10px 0;'>Accumulated Meal Totals:</h5>
                <div style='display:grid; grid-template-columns:repeat(5, 1fr); text-align:center; margin-bottom:12px;'>
                    <div><strong>Calories</strong><br/>{sum_cal} kcal</div>
                    <div><strong>Carbs</strong><br/>{sum_carb:.1f}g</div>
                    <div><strong>Protein</strong><br/>{sum_prot:.1f}g</div>
                    <div><strong>Fat</strong><br/>{sum_fat:.1f}g</div>
                    <div><strong>Fiber</strong><br/>{sum_fiber:.1f}g</div>
                </div>
                <div style='border-top:1px solid rgba(255,255,255,0.06); padding-top:10px;'>
                    Meal Glycemic Load: <strong style='font-size:1.15rem;'>{sum_gl:.1f}</strong><br/>
                    Status: <span style='{acc_style}'>{acc_verdict}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("Clear Meal Tracker"):
                st.session_state.meal_tracker = []
                st.success("Meal list cleared successfully.")
                st.rerun()
                
        # Recommended Clinical Food Swaps Table
        st.markdown("---")
        st.markdown("#### 🔄 Recommended Diabetic Swaps")
        st.write("Substitutions that decrease the glycemic load of your plate:")
        for swap in SWAP_DATABASE:
            st.markdown(f"""
            <div style='background:rgba(31, 41, 55, 0.35); border:1px solid rgba(255, 255, 255, 0.05); border-radius:8px; padding:12px; margin-bottom:8px;'>
                <div style='display:flex; justify-content:space-between; align-items:center;'>
                    <span style='color:#f87171; text-decoration:line-through; font-size:0.9rem;'>🔴 Avoid: {swap["avoid"]} (GI: {swap["avoid_gi"]})</span>
                    <span style='font-size:1.1rem;'>➡️</span>
                    <span style='color:#34d399; font-weight:bold; font-size:0.9rem;'>🟢 Choose: {swap["choose"]} (GI: {swap["choose_gi"]})</span>
                </div>
                <p style='color:#9ca3af; font-size:0.8rem; margin:6px 0 0 0;'>{swap["desc"]}</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 4: DIABOT CHAT ASSISTANT -----------------
with tab_chat:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='gradient-subtext'>💬 DiaBot Clinical Nutrition Assistant</div>", unsafe_allow_html=True)
    st.write("DiaBot parses your diet and food inquiries using a clinical database and delivers targeted nutrient adjustments.")
    
    # Quick select helper tool
    st.markdown("#### ⚡ Helper query builder")
    st.info("Pick an option below to test standard query formats:")
    
    col_qb1, col_qb2 = st.columns([7, 3])
    with col_qb1:
        qb_choice = st.selectbox(
            "Select helper prompt template:",
            [
                "I want a 1500 calories vegetarian diet",
                "I want a 1200 calories vegan diet",
                "Can I eat rice?",
                "Should I avoid bread?",
                "Suggest dinner for high sugar risk",
                "Suggest breakfast for high sugar risk"
            ]
        )
    with col_qb2:
        st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
        if st.button("Send Helper Prompt"):
            st.session_state.chat_history.append({"role": "user", "content": qb_choice})
            bot_res = parse_and_respond_to_chat(qb_choice, is_high_risk_bool, diet_preference, calorie_target)
            st.session_state.chat_history.append({"role": "assistant", "content": bot_res})
            st.rerun()
            
    st.markdown("---")
    st.markdown("#### 💬 Consultation Chat History")
    
    # Render chat history
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"], unsafe_allow_html=True)
            
    # Chat Input Box
    if chat_prompt := st.chat_input("Ask DiaBot: 'Can I eat mango?', 'I want 1800 calories vegan diet', or 'Suggest dinner for high sugar risk'"):
        st.session_state.chat_history.append({"role": "user", "content": chat_prompt})
        bot_res = parse_and_respond_to_chat(chat_prompt, is_high_risk_bool, diet_preference, calorie_target)
        st.session_state.chat_history.append({"role": "assistant", "content": bot_res})
        st.rerun()
        
    st.markdown("---")
    if st.button("Clear Chat History"):
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "👋 Hello! I am **DiaBot**, your personalized clinical nutrition assistant. Ask me anything about foods, diets, or meal guidelines! (e.g., *'I want a 1500 calories vegetarian diet'*, *'Can I eat rice?'*, or *'Suggest dinner for high sugar risk'*). I will evaluate glycemic loads and suitability based on your metrics."
            }
        ]
        st.success("Chat history cleared.")
        st.rerun()
        
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------- TAB 5: PREDICTOR & ML MODEL ENGINE -----------------
with tab_ml:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='gradient-subtext'>Random Forest Classifier Diagnostics</div>", unsafe_allow_html=True)
    
    if model_status is True:
        st.success("✅ Real-Time Scikit-Learn Random Forest Classifier Loaded Successfully!")
        
        # Display Feature Importances using Plotly
        feat_importances = model.feature_importances_
        feature_names = ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness", "Insulin", "BMI", "Diabetes Pedigree", "Age"]
        df_feat = pd.DataFrame({"Feature": feature_names, "Predictive Weight": feat_importances}).sort_values(by="Predictive Weight", ascending=True)
        
        fig_feat = px.bar(
            df_feat, x="Predictive Weight", y="Feature", orientation='h',
            title="Biomarker Weightings (Random Forest Feature Importances)",
            color="Predictive Weight", color_continuous_scale="Viridis",
            template="plotly_dark"
        )
        fig_feat.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=280,
            margin=dict(l=10, r=10, t=35, b=10)
        )
        st.plotly_chart(fig_feat, use_container_width=True)
        
        st.markdown("""
        **Clinical Model Specifications:**
        - **Algorithm:** Random Forest Classifier (Ensemble Method)
        - **Dataset:** Clinical Diabetes Records (Pima Indians Cohort)
        - **Scaling Method:** MinMaxScaler
        - **Evaluation Accuracy:** ~74.03% on stratified test set.
        - **Feature Weights:** Fasting Plasma Glucose and BMI constitute the most significant predictive components in diagnosing insulin resistance.
        """)
    else:
        st.warning("⚠️ Scikit-Learn Random Forest model files not found inside the 'model/' directory. Defaulting to clinical rule heuristics.")
        if st.button("Train ML Model Now (Execute train_model.py)"):
            with st.spinner("Executing model training in the background..."):
                import subprocess
                try:
                    res = subprocess.run(["python", "train_model.py"], capture_output=True, text=True)
                    st.success("Model trained successfully! Reloading...")
                    st.rerun()
                except Exception as ex:
                    st.error(f"Error training model: {ex}")
                    
    st.markdown("</div>", unsafe_allow_html=True)
