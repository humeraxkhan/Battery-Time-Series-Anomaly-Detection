# Battery-Time-Series-Anomaly-Detection
# 🔋 Battery Time-Series Anomaly Detection

## 📌 Overview
Batteries used in electric vehicles, industrial systems, and medical devices generate large volumes of time-series sensor data such as voltage, current, and temperature. Detecting abnormal behavior or early degradation from this data is critical for safety, reliability, and predictive maintenance.

This project implements an **unsupervised anomaly detection pipeline** to identify abnormal battery discharge behavior from multivariate time-series sensor data without requiring labeled failure examples.

---

## 🎯 Objectives
- Analyze real-world battery discharge time-series data
- Engineer meaningful statistical features from raw sensor signals
- Detect anomalous battery behavior using unsupervised machine learning
- Assess algorithm robustness under noisy sensor conditions
- Visualize and interpret detected anomalies

---

## 📊 Dataset
**NASA Battery Dataset**

- Battery discharge experiments conducted under controlled conditions
- Multivariate sensor measurements:
  - Voltage
  - Current
  - Temperature
- Data collected across multiple discharge cycles
- No labeled anomalies (realistic industrial scenario)

---

## 🧠 Methodology

### 1. Data Preprocessing
- Loaded multiple discharge cycle CSV files
- Combined data into a unified time-series
- Verified signal consistency using exploratory plots

---

### 2. Feature Engineering
Raw sensor signals are noisy and unsuitable for direct modeling.  
Rolling statistical features were extracted to capture local battery behavior:

- Rolling mean of voltage
- Rolling standard deviation of voltage
- Rolling mean of current
- Rolling mean of temperature

A sliding window approach provides temporal context while reducing noise.

---

### 3. Anomaly Detection
Because labeled failure data is unavailable, **unsupervised learning** was used.

- Algorithm: **Isolation Forest**
- Rationale:
  - Learns normal behavior from data
  - Flags statistically rare patterns as anomalies
  - Well-suited for high-dimensional sensor data

Each time window is assigned:
- An anomaly score
- A binary label (`normal` or `anomalous`)

---

### 4. Robustness Evaluation
To assess model stability:
- Gaussian noise was injected into feature data
- Anomaly score distributions were compared
- Model sensitivity to sensor noise was evaluated

---

## 📈 Results
- Successfully detected anomalous battery behavior across discharge cycles
- Anomalies aligned with regions of rapid voltage change and unstable operating conditions
- Approximately 5% of time windows were flagged as anomalous
- Model demonstrated stable behavior under noisy conditions

---

## 🛠️ Technologies Used
- Python
- NumPy
- pandas
- scikit-learn
- Matplotlib

---

## 🚀 Key Takeaways
- Demonstrates algorithm development for real-world sensor time-series data
- Highlights the importance of feature engineering in ML pipelines
- Shows practical use of unsupervised learning for predictive maintenance
- Emphasizes robustness and interpretability over black-box modeling

---

## 📌 Future Improvements
- Incorporate additional time-domain and frequency-domain features
- Extend to battery health estimation (State of Health)
- Compare with alternative anomaly detection methods
- Deploy lightweight models for edge analytics

---

## 👤 Author
**Humera Khan**

This project was developed as part of hands-on learning in algorithm development, time-series analysis, and predictive maintenance for real-world systems.
