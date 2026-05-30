import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    print("--------------------------------------------------")
    print("DiaGuard: Training Clinical Diabetes Model")
    print("--------------------------------------------------")
    
    # Define dataset path
    dataset_path = os.path.join("dataset", "diabetes.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please check file locations.")
        
    print(f"Loading diabetes dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # Check dataset dimensions
    print("Dataset Columns:", df.columns.tolist())
    print("Dataset Shape:", df.shape)
    
    # In this dataset, zero values in certain columns are clinically invalid and
    # represent missing observations. We will impute them with the median of non-zero entries.
    columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    print("\nImputing 0 values with column medians...")
    for col in columns_with_zeros:
        # Calculate median using only non-zero values
        median_val = df[df[col] != 0][col].median()
        # Count zero values
        zero_count = (df[col] == 0).sum()
        print(f"  - {col}: replacing {zero_count} zeros with median ({median_val:.2f})")
        df[col] = df[col].replace(0, median_val)
        
    # Split dataset into features (X) and target/label (y)
    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]
    
    # Perform stratified train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features using MinMaxScaler
    print("\nScaling features using MinMaxScaler...")
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the Random Forest Classifier
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=5,
        random_state=42,
        class_weight='balanced'  # Balance class weights to handle class skew
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model predictions
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Evaluation Metrics:")
    print(f"  - Accuracy on Test Set: {acc:.4%}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Ensure model directory exists
    model_dir = "model"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        print(f"Created directory: {model_dir}")
        
    # Save the model and scaler artifacts
    model_path = os.path.join(model_dir, "diabetes_model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    
    print(f"\nSaving model to {model_path}...")
    joblib.dump(model, model_path)
    print(f"Saving scaler to {scaler_path}...")
    joblib.dump(scaler, scaler_path)
    
    print("Model training and serialization completed successfully!")
    
    # Output feature importances for clinical feedback
    importances = model.feature_importances_
    features = X.columns
    indices = np.argsort(importances)[::-1]
    
    print("\nBiomarker Feature Importances:")
    for i, idx in enumerate(indices):
        print(f"  {i+1}. {features[idx]:<25}: {importances[idx]:.4%}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    main()
