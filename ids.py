import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

def load_data():
    train = pd.read_csv("UNSW_NB15_training-set.csv")
    test = pd.read_csv("UNSW_NB15_testing-set.csv")
    return train, test

def preprocess(train, test):
    df = pd.concat([train, test])
    df = df.drop(columns=['id'], errors='ignore')
    df = df.fillna(0)
    cat_cols = ['proto', 'service', 'state']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    y = df['attack_cat']
    X = df.drop(['attack_cat', 'label'], axis=1)
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, encoders, y_encoder

train, test = load_data()
X, y, scaler, encoders, y_encoder = preprocess(train, test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

importances = model.feature_importances_

plt.figure(figsize=(10, 5))
plt.bar(range(len(importances)), importances)
plt.title("Feature Importance")
plt.xlabel("Feature Index")
plt.ylabel("Importance")
plt.show()

sample = X_test[0].reshape(1, -1)

prediction = model.predict(sample)
predicted_label = y_encoder.inverse_transform(prediction)

actual_label = y_encoder.inverse_transform([y_test[0]])

print("\n--- Sample Prediction ---")
print("Actual Label:   ", actual_label[0])
print("Predicted Label:", predicted_label[0])

proba = model.predict_proba(sample)
confidence = np.max(proba)

print("Prediction Confidence:", round(confidence, 3))