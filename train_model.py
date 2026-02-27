import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import json
# -------------------------------
# Feature Extraction Function
# -------------------------------
def extract_features(url):
    parsed = urlparse(str(url))
    features = []

    features.append(1 if re.search(r'(\d{1,3}\.){3}\d{1,3}', str(url)) else 0)
    features.append(1 if len(str(url)) > 54 else 0)
    features.append(1 if "@" in str(url) else 0)
    features.append(1 if str(url).count("//") > 1 else 0)
    features.append(1 if "-" in parsed.netloc else 0)
    features.append(1 if parsed.netloc.count('.') > 2 else 0)
    features.append(1 if str(url).startswith("https") else 0)
    features.append(1 if len(parsed.netloc) > 10 else 0)
    features.append(1 if "login" in str(url).lower() else 0)

    return features

# -------------------------------
# Load Dataset
# -------------------------------
print("Loading dataset...")
df = pd.read_csv("phishing.csv")

url_column = df.columns[0]
label_column = df.columns[-1]

urls = df[url_column]
y = df[label_column]

print("Extracting features...")
X = np.array([extract_features(u) for u in urls])

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# -------------------------------
# Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# Evaluation Metrics
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")

# -------------------------------
# Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("Confusion matrix saved as confusion_matrix.png")

# -------------------------------
# Feature Importance
# -------------------------------
feature_names = [
    "IP Address",
    "Long URL",
    "@ Symbol",
    "Double Slash",
    "Hyphen in Domain",
    "Subdomain Count",
    "HTTPS",
    "Domain Length",
    "Login Keyword"
]

importances = model.feature_importances_

plt.figure(figsize=(8,5))
plt.barh(feature_names, importances)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("Feature importance saved as feature_importance.png")
# -------------------------------
# Save Metrics to File
# -------------------------------
metrics = {
    "accuracy": round(accuracy * 100, 2),
    "precision": round(precision * 100, 2),
    "recall": round(recall * 100, 2),
    "f1": round(f1 * 100, 2)
}
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f)

print("Metrics saved.")

# -------------------------------
# Save Confusion Matrix to static folder
# -------------------------------
os.makedirs("static", exist_ok=True)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("static/confusion_matrix.png")
plt.close()

print("Confusion matrix saved in static folder.")
