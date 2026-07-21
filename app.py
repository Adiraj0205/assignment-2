# Assignment-2.py

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("=" * 60)
print("First Five Records")
print("=" * 60)

print(df.head())

print("\n")

# -------------------------------
# Dataset Information
# -------------------------------

print("=" * 60)
print("Dataset Information")
print("=" * 60)

print(df.info())

print("\n")

# -------------------------------
# Numerical Features
# -------------------------------

numerical_features = df.select_dtypes(include=['int64', 'float64']).columns

print("=" * 60)
print("Numerical Features")
print("=" * 60)

print(list(numerical_features))

print("\n")

# -------------------------------
# Categorical Features
# -------------------------------

categorical_features = df.select_dtypes(include=['object']).columns

print("=" * 60)
print("Categorical Features")
print("=" * 60)

print(list(categorical_features))

print("\n")

# -------------------------------
# Target Variable
# -------------------------------

print("=" * 60)
print("Target Variable")
print("=" * 60)

print("Target Variable is : Churn")

print("\n")

# -------------------------------
# Missing Values
# -------------------------------

print("=" * 60)
print("Missing Values")
print("=" * 60)

print(df.isnull().sum())

print("\n")

# -------------------------------
# totalcharges contains blank spaces
# -------------------------------

df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)

df["TotalCharges"] = df["TotalCharges"].astype(float)

df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

print("=" * 60)
print("Missing Values After Handling")
print("=" * 60)

print(df.isnull().sum())

print("\n")

# -------------------------------
# Encode Categorical Columns
# -------------------------------

encoder = LabelEncoder()

for column in df.columns:

    if df[column].dtype == 'object':

        df[column] = encoder.fit_transform(df[column])

print("=" * 60)
print("Encoded Dataset")
print("=" * 60)

print(df.head())

print("\n")

# -------------------------------
# Features and Target
# -------------------------------

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("=" * 60)
print("Feature Shape")
print("=" * 60)

print(X.shape)

print("\n")

print("=" * 60)
print("Target Shape")
print("=" * 60)

print(y.shape)

print("\n")

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("=" * 60)
print("Training Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)
print("=" * 60)
# -------------------------------
# Logistic Regression Model
# -------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\n")
print("=" * 60)
print("Model Training Completed")
print("=" * 60)

# -------------------------------
# Prediction
# -------------------------------

y_pred = model.predict(X_test)

print("\n")
print("=" * 60)
print("First 20 Predictions")
print("=" * 60)

for actual, predicted in zip(y_test[:20], y_pred[:20]):
    print(f"Actual: {actual}  Predicted: {predicted}")

# -------------------------------
# Evaluation Metrics
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("\n")
print("=" * 60)
print("Model Evaluation")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# -------------------------------
# Classification Report
# -------------------------------

print("\n")
print("=" * 60)
print("Classification Report")
print("=" * 60)

print(classification_report(y_test, y_pred))

# -------------------------------
# Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\n")
print("=" * 60)
print("Confusion Matrix")
print("=" * 60)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()

# -------------------------------
# Observations
# -------------------------------

print("\n")
print("=" * 60)
print("Observations")
print("=" * 60)

print("1. Logistic Regression predicts customer churn with good overall accuracy.")
print("2. The model performs well in identifying customers who are likely to churn.")
print("3. Precision and Recall indicate that the model is suitable for churn prediction, although some customers may still be misclassified.")

# -------------------------------
# End of Program
# -------------------------------

print("\n")
print("=" * 60)
print("Assignment Completed Successfully")
print("=" * 60)