import joblib
import pandas as pd

def predict_default(input_dict):
    model = joblib.load("models/loan_model.pkl")
    input_df = pd.DataFrame([input_dict])
    prob = model.predict_proba(input_df)[0][1]
    return prob
