# DiaGuard 🩺

DiaGuard is an advanced, premium, and beginner-friendly Streamlit web application designed for clinical diabetes prediction, daily macronutrient planning, smart food glycemic indexing, and interactive nutrition assistance.

It combines an ensemble machine learning model (Random Forest Classifier) with a customized nutrition system to provide real-time biomarkers review and diet recommendation schedules.

---

## 🌟 Key Features

1. **🏥 Health Dashboard**: 
   - Interactive diagnostic indicators showcasing your blood glucose and BMI against clinical boundaries.
   - Dynamic 3-tier risk evaluation showing **Low Risk**, **Medium Risk**, or **High Risk** depending on the ML model's probabilities.
   - High-contrast clinical warnings listing personal **Risk Factors** based on abnormal inputs.
   - Graphic visuals indicating calorie splits across breakfast, lunch, snack, and dinner.

2. **🥗 Calorie-Scaled Meal Planner**:
   - Generates daily meal suggestions tailored to **Vegetarian**, **Vegan**, or **Non-Vegetarian** preferences.
   - Automatically scales food weights (grams), proteins, and carbs dynamically to match your calorie target.
   - Includes custom clinical do's and don'ts guidelines based on your risk prediction.

3. **🔍 Smart Nutrition Tracker**:
   - Live search tool across a database of 35 standard foods.
   - Displays Glycemic Index (GI), Glycemic Load (GL) for a specific portion, calories, and macros.
   - Contains a **Meal Accumulator Calculator** to build custom plates and track aggregate calories and glycemic load with warnings.

4. **💬 DiaBot Chat Assistant**:
   - A rule-based conversational assistant that answers specific diet queries:
     - *"I want a 1500 calories vegetarian diet"* (returns a 1500 kcal vegetarian meal suggestion plan in the chat).
     - *"Can I eat rice?"* or *"Should I avoid bread?"* (delivers glycemic index comparison table and metabolic recommendations).
     - *"Suggest dinner for high sugar risk"* (returns custom low-GI high-protein dinner suggestions).
     - Individual portion queries like *"Is 150g of bitter gourd healthy?"*

5. **⚙️ Clinical Model Engine**:
   - Real-time display of Random Forest feature importances.
   - Simple background re-training interface directly from the UI.

---

## 📁 Project Directory Structure

```text
DiabetesPredictionModel/
│
├── dataset/
│   └── diabetes.csv           # Clinical dataset (Pima Indians Cohort)
│
├── model/
│   ├── diabetes_model.joblib  # Serialized Random Forest classifier
│   └── scaler.joblib          # Normalized MinMax scaler
│
├── app.py                     # Main Streamlit application
├── train_model.py             # Machine learning model training script
├── requirements.txt           # Python library dependencies
├── stethoscope.png            # App stethoscope/doctor header asset
└── README.md                  # Project documentation (this file)
```

---

## 🚀 Setup & Installation

### Prerequisite
Ensure you have **Python 3.8+** installed on your system.

### 1. Clone or Open the Directory
Navigate to the project folder where the files are located:
```bash
cd DiabetesPredictionModel
```

### 2. Install Dependencies
Install all required libraries using pip:
```bash
pip install -r requirements.txt
```

### 3. Train the Machine Learning Model
Before starting the Streamlit application, run the training script to clean the data and train the classifier. This will create the `model/` folder and generate the required serialized files:
```bash
python train_model.py
```

### 4. Run the Streamlit Application
Launch the web interface using:
```bash
streamlit run app.py
```
This will spin up a local development server and automatically open the application in your default web browser (usually at `http://localhost:8501`).

---

## 🧠 Machine Learning Details

The model used is a **Random Forest Classifier** trained on clinical patient features:
- **Imputation**: Clinical invalid zeroes (missing measurements) in features like glucose and insulin are handled by substituting them with column medians.
- **Normalization**: Features are scaled using `MinMaxScaler` to ensure standard bounds.
- **Addressing Class Skew**: The random forest uses `class_weight='balanced'` to offset target imbalance (74.03% validation accuracy).
- **Key Determinant**: Fasting plasma glucose and BMI represent over 47% of predictive importance during risk calculations.

---

## 💡 Beginner-Friendly Tips

- **Sidebar Inputs**: Modify the diagnostic variables in the sidebar Diagnostics Panel to see how the gauge chart in the main dashboard changes. Use the **Clinical Preset Profile** dropdown to quickly load sample profiles (e.g. *Healthy Athlete* vs. *High Diabetes Risk*).
- **Calorie Override**: Check **Auto-calculate from BMR/TDEE** to let the app determine your calories based on your biological gender, activity level, and weight goal. Uncheck it to enter a custom manual calorie budget.
- **Custom Meals**: Use the **Smart Nutrition Tracker** tab to query specific ingredients, select the portion weight, and add them. The total meal tracker will automatically calculate your plate's Glycemic Load!
