# 🏦 Loan Risk Calculator

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)

A machine learning application that predicts loan default probability using borrower information. Built with Python, Scikit-learn, and Streamlit for banking, PE, and fintech applications.

## 🎯 Features

- **Machine Learning Model**: Logistic Regression with preprocessing pipeline
- **Web Interface**: Interactive Streamlit app for real-time predictions
- **Risk Assessment**: Color-coded risk levels with approval recommendations
- **Feature Engineering**: Automated preprocessing for numerical and categorical data
- **Model Evaluation**: Comprehensive metrics including ROC-AUC, precision, recall

## 📁 Project Structure

```
loan-risk-calculator/
├── data/                 # Dataset storage
│   └── credit_risk.csv   # Credit risk dataset
├── notebooks/            # Jupyter notebooks for EDA
│   └── eda_notebook.ipynb
├── models/               # Trained ML models
│   └── loan_model.pkl    # Serialized model
├── modules/              # Core ML modules
│   ├── preprocess.py     # Data preprocessing
│   ├── train_model.py    # Model training
│   ├── evaluate.py       # Model evaluation
│   └── predictor.py      # Prediction utilities
├── app.py               # Streamlit web application
├── train.py             # Training pipeline
├── requirements.txt     # Python dependencies
└── README.md           # Project documentation
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone repository
git clone <repository-url>
cd loan-risk-calculator

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model
```bash
# Run the complete training pipeline
python train.py
```

### 3. Launch Web App
```bash
# Start Streamlit application
streamlit run app.py
```

The app will be available at `http://localhost:8501`

## 📊 Model Performance

- **Algorithm**: Logistic Regression with preprocessing pipeline
- **Features**: Age, income, credit score, loan amount, employment length, home ownership, loan purpose, debt-to-income ratio
- **Accuracy**: ~87% on test set
- **ROC-AUC**: ~0.65
- **Key Predictors**: Credit score, debt-to-income ratio, home ownership

## 🔍 Usage Examples

### Web Interface
1. Open the Streamlit app
2. Enter borrower information:
   - Age: 35
   - Annual Income: $75,000
   - Credit Score: 720
   - Loan Amount: $25,000
   - Employment Length: 5-10 years
   - Home Ownership: MORTGAGE
   - Loan Purpose: debt_consolidation
   - Debt-to-Income: 0.25
3. Click "Predict Default Risk"
4. View risk assessment and recommendation

### Programmatic Usage
```python
from modules.predictor import predict_default

borrower_data = {
    "age": 35,
    "income": 75000,
    "credit_score": 720,
    "loan_amount": 25000,
    "employment_length": "5-10 years",
    "home_ownership": "MORTGAGE",
    "loan_purpose": "debt_consolidation",
    "debt_to_income": 0.25
}

default_probability = predict_default(borrower_data)
print(f"Default Risk: {default_probability:.1%}")
```

## 📈 Model Development

### Exploratory Data Analysis
Run the Jupyter notebook for detailed data analysis:
```bash
jupyter notebook notebooks/eda_notebook.ipynb
```

### Model Training Pipeline
The training pipeline includes:
1. **Data Loading**: Sample dataset generation or Kaggle data import
2. **Preprocessing**: Feature scaling, encoding, train/test split
3. **Model Training**: Logistic regression with cross-validation
4. **Evaluation**: Performance metrics and feature importance
5. **Model Serialization**: Save trained model for deployment

## 🚀 Deployment Options

### Streamlit Cloud (Recommended)
1. Push code to GitHub repository
2. Connect to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy directly from repository

### Local Docker
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

### Heroku
```bash
# Add Procfile
echo "web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0" > Procfile

# Deploy
heroku create your-app-name
git push heroku main
```

## 🎯 Business Applications

- **Banks**: Automated loan approval screening
- **Credit Unions**: Risk assessment for member loans
- **Fintech**: Real-time lending decisions
- **Private Equity**: Portfolio company credit analysis
- **Insurance**: Premium calculation for credit insurance

## 🔧 Customization

### Adding New Features
1. Update `modules/preprocess.py` with new feature handling
2. Retrain model with `python train.py`
3. Update Streamlit interface in `app.py`

### Model Improvements
- Try Random Forest: Modify `modules/train_model.py`
- Add XGBoost: Install xgboost and update training script
- Feature engineering: Create interaction terms, polynomial features
- Hyperparameter tuning: Add GridSearchCV or RandomizedSearchCV

## 📝 Data Sources

- **Kaggle**: Credit Risk Dataset
- **Sample Data**: Synthetic dataset for demonstration
- **Custom Data**: Replace with your organization's loan data

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

For questions or collaborations:
- Email: your.email@domain.com
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)
- GitHub: [Your GitHub](https://github.com/yourusername)

---

**Note**: This is a demonstration project. For production use, ensure compliance with financial regulations and implement additional security measures.
