"""
Main training script for the Loan Risk Calculator
Demonstrates the complete ML pipeline from data loading to model evaluation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import sys
import os

# Add modules to path
sys.path.append('modules')

from preprocess import preprocess_data
from train_model import train_model
from evaluate import evaluate_model

def main():
    print("🏦 Loan Risk Calculator - Training Pipeline")
    print("=" * 50)
    
    # Step 1: Load data
    print("📊 Step 1: Loading data...")
    try:
        df = pd.read_csv("data/credit_risk.csv")
        print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError:
        print("❌ Dataset not found. Please run the EDA notebook first to generate sample data.")
        return
    
    # Step 2: Preprocess data
    print("\n🔧 Step 2: Preprocessing data...")
    X, y, preprocessor = preprocess_data(df, target_column="loan_default")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"✅ Train set: {X_train.shape[0]} samples")
    print(f"✅ Test set: {X_test.shape[0]} samples")
    print(f"✅ Default rate in train: {y_train.mean():.1%}")
    print(f"✅ Default rate in test: {y_test.mean():.1%}")
    
    # Step 3: Train model
    print("\n🤖 Step 3: Training model...")
    model = train_model(X_train, y_train, preprocessor)
    print("✅ Model trained and saved to models/loan_model.pkl")
    
    # Step 4: Evaluate model
    print("\n📈 Step 4: Evaluating model...")
    evaluate_model(model, X_test, y_test)
    
    # Step 5: Feature importance (if available)
    print("\n🔍 Step 5: Feature Analysis...")
    try:
        # Get feature names after preprocessing
        feature_names = (
            list(X.select_dtypes(include=['int64', 'float64']).columns) +
            list(model.named_steps['preprocessor']
                .named_transformers_['cat']
                .get_feature_names_out(X.select_dtypes(include=['object']).columns))
        )
        
        # Get feature importance (for logistic regression, use coefficients)
        if hasattr(model.named_steps['classifier'], 'coef_'):
            importances = abs(model.named_steps['classifier'].coef_[0])
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print("Top 5 most important features:")
            for idx, row in feature_importance.head().iterrows():
                print(f"  {row['feature']}: {row['importance']:.3f}")
    except Exception as e:
        print(f"Feature importance analysis failed: {e}")
    
    print("\n✅ Training pipeline completed successfully!")
    print("🚀 You can now run the Streamlit app: streamlit run app.py")

if __name__ == "__main__":
    main()