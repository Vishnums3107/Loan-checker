from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

def train_model(X, y, preprocessor):
    clf = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000))
    ])
    clf.fit(X, y)
    joblib.dump(clf, "models/loan_model.pkl")
    return clf
