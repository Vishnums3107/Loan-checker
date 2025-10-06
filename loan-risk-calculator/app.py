import streamlit as st
import joblib
import pandas as pd
import os

st.title("🏦 Loan Risk Calculator")

# Check if model exists
model_path = "models/loan_model.pkl"
if not os.path.exists(model_path):
    st.error("❌ Model not found! Please train the model first by running:")
    st.code("python train.py")
    st.info("💡 Or run the EDA notebook first to generate sample data, then train the model.")
    st.stop()

try:
    model = joblib.load(model_path)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

st.markdown("### Enter Borrower Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 30)
    income = st.number_input("Annual Income ($)", 0, 1000000, 50000)

with col2:
    credit_score = st.number_input("Credit Score", 300, 850, 650)
    loan_amount = st.number_input("Loan Amount ($)", 1000, 500000, 10000)

employment_length = st.selectbox("Employment Length", 
    ["< 1 year", "1-3 years", "3-5 years", "5-10 years", "10+ years"])

home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE"])

loan_purpose = st.selectbox("Loan Purpose", 
    ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"])

debt_to_income = st.slider("Debt-to-Income Ratio", 0.0, 0.6, 0.2, 0.01)

if st.button("🔍 Predict Default Risk", type="primary"):
    try:
        input_df = pd.DataFrame([{
            "age": age,
            "income": income,
            "credit_score": credit_score,
            "loan_amount": loan_amount,
            "employment_length": employment_length,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "debt_to_income": debt_to_income
        }])
        
        prob = model.predict_proba(input_df)[0][1]
        
        st.markdown("### 📊 Risk Assessment Results")
        
        # Display probability
        st.metric("Default Probability", f"{prob:.1%}")
        
        # Risk level
        if prob < 0.1:
            risk_level = "🟢 Low Risk"
            risk_color = "green"
        elif prob < 0.25:
            risk_level = "🟡 Medium Risk"
            risk_color = "orange"
        else:
            risk_level = "🔴 High Risk"
            risk_color = "red"
        
        st.markdown(f"**Risk Level:** {risk_level}")
        
        # Progress bar
        st.progress(min(prob, 1.0))
        
        # Recommendation
        if prob < 0.15:
            st.success("✅ **Recommendation:** APPROVE - Low default risk")
        elif prob < 0.3:
            st.warning("⚠️ **Recommendation:** REVIEW - Medium risk, consider additional factors")
        else:
            st.error("❌ **Recommendation:** REJECT - High default risk")
            
    except Exception as e:
        st.error(f"❌ Prediction error: {e}")

st.markdown("---")
st.markdown("**Note:** This is a demonstration model. In production, additional factors and validation would be required.")
