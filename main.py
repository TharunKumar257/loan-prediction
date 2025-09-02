# loan_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_data():
    # Load dataset
    df = pd.read_csv("dataset.csv")
    return df

def preprocess_data(df):
    # Drop ID column
    df = df.drop("Loan_ID", axis=1)

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    # Encode categorical variables
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col])

    # Features & target
    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"{model.__class__.__name__} Accuracy: {acc:.2f}")
    print(classification_report(y_test, predictions))
    return acc

def train_and_compare():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)

    models = [
        LogisticRegression(max_iter=500),
        SVC(kernel="linear"),
        RandomForestClassifier(n_estimators=100, random_state=42)
    ]

    results = {}
    for model in models:
        acc = evaluate_model(model, X_train, X_test, y_train, y_test)
        results[model.__class__.__name__] = acc

    print("\n--- Model Comparison ---")
    for name, acc in results.items():
        print(f"{name}: {acc:.2f}")

if __name__ == "__main__":
    train_and_compare()

