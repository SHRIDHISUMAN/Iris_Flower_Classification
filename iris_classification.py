# ============================
# Iris Flower Classification
# ============================

# Import Libraries
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Create folders if they don't exist
os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)


# Load Dataset
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nStatistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nClass Distribution")
print(df["species"].value_counts())

# Exploratory Data Analysis
sns.pairplot(df, hue="species")
plt.savefig("images/pairplot.png")
plt.close()


# Feature Selection
X = df.drop("species", axis=1)
y = df["species"]

print("\nFeatures Shape:", X.shape)
print("Labels Shape:", y.shape)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Train Model
model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy")
print(f"{accuracy:.2f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.savefig("images/confusion_matrix.png")
plt.close()

# Save Model
joblib.dump(model, "models/iris_model.pkl")

print("\nModel saved successfully!")

print("\nProject Completed Successfully!")