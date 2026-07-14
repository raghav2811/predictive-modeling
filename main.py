# ==================================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# Titanic Survival Prediction
# ==================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv("train.csv")

print("="*60)
print("First 5 Rows")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

# --------------------------------------------------
# Data Cleaning
# --------------------------------------------------

# Remove duplicates
df.drop_duplicates(inplace=True)

# Drop unnecessary columns
df.drop(columns=["PassengerId","Name","Ticket","Cabin"], inplace=True)

# Fill missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Encode categorical variables
encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])

print("\nCleaned Dataset")
print(df.head())

# --------------------------------------------------
# Split Features and Target
# --------------------------------------------------

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# Train Models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append([name, accuracy])

    print("\n" + "="*50)
    print(name)
    print("="*50)

    print("Accuracy:", round(accuracy*100,2),"%")

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

# --------------------------------------------------
# Compare Accuracy
# --------------------------------------------------

results_df = pd.DataFrame(results, columns=["Model","Accuracy"])

print("\nModel Comparison")
print(results_df)

best_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)

# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues",
    xticklabels=["Not Survived","Survived"],
    yticklabels=["Not Survived","Survived"]
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --------------------------------------------------
# ROC Curve
# --------------------------------------------------

y_prob = best_model.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(7,6))

plt.plot(fpr, tpr,
         label="Random Forest (AUC = %.3f)" % auc)

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.show()

# --------------------------------------------------
# Feature Importance
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8,5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")

plt.show()

# --------------------------------------------------
# Final Results
# --------------------------------------------------

print("\n" + "="*60)

print("Best Model : Random Forest")

print("Accuracy :", round(
    accuracy_score(y_test, y_pred)*100,
    2
), "%")

print("ROC-AUC :", round(auc,3))

print("\nTop Important Features")

print(importance)

print("\nProject Completed Successfully!")