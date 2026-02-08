# ==========================================
# Battery Time-Series Anomaly Detection
# ==========================================

# 1. Imports
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

print("Python executable:", sys.executable)
print("All imports successful")


# ==========================================
# 2. Dataset path (CHANGE ONLY IF LOCATION MOVES)
# ==========================================
BASE_PATH = r"C:\Users\DELL\Downloads\archive(2)\cleaned_dataset\data"

print("Files in dataset folder:", os.listdir(BASE_PATH)[:10])


# ==========================================
# 3. Load MULTIPLE discharge files
# ==========================================
dataframes = []

# Load first 30 cycles (enough for project)
for file in sorted(os.listdir(BASE_PATH))[:30]:
    file_path = os.path.join(BASE_PATH, file)
    df = pd.read_csv(file_path)
    df["cycle"] = file  # track cycle
    dataframes.append(df)

data = pd.concat(dataframes, ignore_index=True)

print("Combined data shape:", data.shape)
print("Columns:", data.columns)
print(data.head())


# ==========================================
# 4. Plot raw signals (sanity check)
# ==========================================
plt.figure(figsize=(12,4))
plt.plot(data["Voltage_measured"], label="Voltage", alpha=0.8)
plt.plot(data["Current_measured"], label="Current", alpha=0.6)
plt.plot(data["Temperature_measured"], label="Temperature", alpha=0.6)
plt.legend()
plt.title("Battery Discharge Signals (Raw)")
plt.xlabel("Time Index")
plt.show()


# ==========================================
# 5. Feature Engineering (Rolling statistics)
# ==========================================
WINDOW = 50

features = pd.DataFrame()
features["voltage_mean"] = data["Voltage_measured"].rolling(WINDOW).mean()
features["voltage_std"] = data["Voltage_measured"].rolling(WINDOW).std()
features["current_mean"] = data["Current_measured"].rolling(WINDOW).mean()
features["temp_mean"] = data["Temperature_measured"].rolling(WINDOW).mean()

features = features.dropna()

print("Feature shape:", features.shape)
print(features.head())


# ==========================================
# 6. Train Anomaly Detection Model
# ==========================================
# ==========================================
# 6. Train Anomaly Detection Model
# ==========================================

feature_cols = ["voltage_mean", "voltage_std", "current_mean", "temp_mean"]
X = features[feature_cols]

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42
)

model.fit(X)

# Compute anomaly scores
features["anomaly_score"] = model.decision_function(X)

# Predict anomalies (ONLY using original features)
features["anomaly"] = model.predict(X)

print("Anomaly counts:")
print(features["anomaly"].value_counts())



# ==========================================
# 7. Plot detected anomalies
# ==========================================
plt.figure(figsize=(12,4))
plt.plot(features["voltage_mean"].values, label="Voltage Mean")

anomaly_idx = features.index[features["anomaly"] == -1]
plt.scatter(
    anomaly_idx,
    features.loc[anomaly_idx, "voltage_mean"],
    color="red",
    s=10,
    label="Anomaly"
)

plt.legend()
plt.title("Detected Battery Anomalies")
plt.xlabel("Time Index")
plt.show()


# ==========================================
# 8. Robustness Check (Noise Injection)
# ==========================================
noise = np.random.normal(0, 0.02, features[["voltage_mean", "voltage_std", "current_mean", "temp_mean"]].shape)

noisy_features = features[["voltage_mean", "voltage_std", "current_mean", "temp_mean"]] + noise
noisy_scores = model.decision_function(noisy_features)

plt.figure(figsize=(8,4))
plt.hist(features["anomaly_score"], bins=50, alpha=0.6, label="Clean")
plt.hist(noisy_scores, bins=50, alpha=0.6, label="Noisy")
plt.legend()
plt.title("Anomaly Score Robustness")
plt.show()

print("PROJECT RUN COMPLETED SUCCESSFULLY")
