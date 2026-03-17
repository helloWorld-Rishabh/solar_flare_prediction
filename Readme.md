# Solar Flare Prediction & Analysis Suite

### **Predicting Solar Eruptions through Machine Learning and Deep Temporal Modeling**

As humanity increases its dependence on space-borne technology and prepares for renewed lunar and Martian exploration, precise solar flare forecasting has transitioned from scientific curiosity to a matter of **civil defense and economic necessity**.  

This suite provides a multi-faceted analytical framework designed to bridge the gap between raw astrophysical observations and actionable predictive intelligence.

By leveraging the **McIntosh Classification System** for sunspot morphology and high-resolution **X-ray flux from the RHESSI mission**, this project implements a hierarchy of models—from linear statistical baselines to deep recurrent architectures.

---

## 📂 Project Architecture

The suite is divided into two primary analytical paradigms, each addressing a distinct aspect of solar flare prediction.

---

### 1. Morphological Classification (Tabular Data)

**Directory:** `tabular_data/`  

This module utilizes a curated dataset of **1,389 active region observations** to classify the likelihood of a flare occurrence within a 24-hour window.

- **Physics Foundation**: Uses magnetic complexity proxies via the **McIntosh $Zpc$ classification** (Zurich Class, Spot Size, Distribution).
- **Linear Baseline (`logistic_regression.py`)**: Implements logistic regression using log-odds mapping.
- **Deep Learning (`NN_classifier.py`)**: Implements a **SolarFlareANN** with architecture  
  `256 → 128 → 64 → 32` to learn non-linear magnetic interactions.
- **Imbalance Handling**:
  - Flare rate: **~5.26%**
  - Uses `WeightedRandomSampler`
  - Applies `pos_weight = 4.36` in `BCEWithLogitsLoss`

---

### 2. Temporal Regression (Time-Series Forecasting)

**Directory:** `Time_series/`  

This module focuses on identifying precursor patterns in high-resolution solar activity data.

- **Data Source**: RHESSI satellite X-ray flux  
  - 6–12 keV → thermal plasma  
  - 25–50 keV → non-thermal electrons  
- **Model (`Time_series.py`)**:
  - **LSTM (Long Short-Term Memory)**
  - Sequence length = **20**
- **Objective**:
  - Predict **Time to Next Flare**
  - Minimize **Mean Squared Error (MSE)**
  - Capture temporal "acceleration" of solar activity

---

### 3. Solar Cycle Visualization & Analytics

**Directory:** `Solar_Analysis_Visualization/`  

A dedicated module for long-term solar activity analysis and visualization.

- **Cycle Prediction**: SARIMA-based forecasting (next 6 years)
- **Dashboards**:
  - Monthly activity trends
  - Flare intensity distributions
  - Duration analysis
- Models the **11-year solar cycle**

---

## 📊 Performance Benchmarks

Deep learning models provide significant improvements over classical baselines.

| Model | Task | Key Metric | Value | Interpretation |
|------|------|-----------|------|---------------|
| Logistic Regression | Classification | Recall | 0.55 | Detects ~50% of flares |
| SolarFlareANN | Classification | **Recall** | **0.83** | High sensitivity detection |
| Statistical Baseline | Regression | MAE | 2.37h | Naive average prediction |
| LSTM Regressor | Regression | **MAE** | **1.69h** | **~28% improvement** |

---

