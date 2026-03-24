# 🚀 Deep Space AI: Real-Time Anomaly Detection & Autonomous Decision Support System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-green.svg)]()

> **Author:** Aananya Sahni | BSc University Coursework | 2026  
> **Hardware:** Optimised for NVIDIA A100 / T4 GPU (Google Colab)

---

## 📋 Project Overview

This project develops an AI-powered real-time anomaly detection and autonomous decision support system designed for deep space missions. Using telemetry data from spacecraft engine sensors (based on NASA CMAPSS FD001), the system detects anomalies, predicts Remaining Useful Life (RUL), forecasts future sensor readings, and provides a 3-tier autonomous decision engine for mission-critical response.

### Key Achievements

| Model | Metric | Score |
|---|---|---|
| Isolation Forest (Baseline) | F1-Score | **0.667** |
| LSTM Autoencoder | F1-Score | 0.462 |
| Transformer Autoencoder | F1-Score | 0.633 |
| Solar Weather Transformer | F1-Score | **0.917** |
| RUL Predictor (CNN-LSTM) | MAE | 16.67 cycles |

---

## 🗂️ Repository Structure

```
DeepSpaceAI/
├── notebooks/
│   └── Coursework.ipynb          # Main Jupyter notebook (full pipeline)
├── dashboard/
│   └── app.py                    # Streamlit Mission Control Dashboard
├── data/
│   ├── engine_dataset.csv        # NASA CMAPSS FD001 engine telemetry (192 samples)
│   ├── solar_dataset.csv         # Solar weather event dataset (8640 samples)
│   ├── stream_results.csv        # Streaming inference results
│   └── drift_events.csv          # Detected concept drift events
├── models/
│   ├── lstm_autoencoder.keras    # Trained LSTM Autoencoder
│   ├── lstm_forecaster.keras     # LSTM multi-step forecaster
│   ├── rul_predictor.keras       # CNN-LSTM RUL predictor
│   ├── solar_transformer.keras   # Solar Weather Transformer AE
│   └── transformer_autoencoder.keras  # Transformer Autoencoder
├── plots/
│   ├── eda_*.png                 # Exploratory Data Analysis charts
│   ├── lstm_*.png                # LSTM model results
│   ├── transformer_*.png         # Transformer model results
│   ├── if_*.png                  # Isolation Forest results
│   ├── rul_*.png                 # RUL prediction plots
│   ├── forecast_*.png            # Forecasting plots
│   ├── roc_comparison.png        # ROC curves all models
│   └── model_comparison.png      # Final model comparison
├── reports/
│   ├── isolation_forest_report.txt
│   ├── lstm_autoencoder_report.txt
│   ├── model_comparison.csv
│   └── project_summary.txt
├── requirements.txt
└── README.md
```

---

## 🧠 System Architecture

```
Raw Telemetry (NASA CMAPSS / Simulated)
         │
         ▼
 ┌───────────────────┐
 │  EDA & Preprocessing│   ← MinMaxScaler, EMA smoothing, PCA
 └────────┬──────────┘
          │
    ┌─────┴──────────────────────────────────┐
    │                                        │
    ▼                                        ▼
┌──────────────┐                    ┌──────────────────┐
│ Anomaly Det. │                    │  Forecasting/RUL │
│              │                    │                  │
│ • Isolation  │                    │ • LSTM Forecaster│
│   Forest     │                    │ • CNN-LSTM RUL   │
│ • LSTM AE    │                    └────────┬─────────┘
│ • Transformer│                             │
│   AE         │                             │
└──────┬───────┘                             │
       │                                     │
       └──────────────┬──────────────────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │  3-Tier Decision Engine │
         │  CRITICAL / HIGH /      │
         │  MEDIUM / NOMINAL       │
         └────────────┬───────────┘
                      │
                      ▼
         ┌────────────────────────┐
         │  Streamlit Dashboard   │
         │  Mission Control UI    │
         └────────────────────────┘
```

---

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/annaya/deep-space-ai.git
cd deep-space-ai

# Install dependencies
pip install -r requirements.txt

# Run the notebook
jupyter notebook notebooks/Coursework.ipynb

# Launch the dashboard
streamlit run dashboard/app.py
```

---

## 📦 Requirements

```
tensorflow>=2.12
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
streamlit>=1.28
```

---

## 🔬 Models

### 1. Isolation Forest (Baseline)
- Unsupervised anomaly detection with dynamic contamination parameter
- **Accuracy: 90%** | **F1: 0.667**

### 2. LSTM Autoencoder
- Stacked LSTM encoder-decoder for temporal anomaly detection
- Sliding window sequences (seq_length=30)
- **Accuracy: 87%** | **F1: 0.462**

### 3. Transformer Autoencoder (Extension)
- Multi-head attention-based autoencoder
- fp16-safe mixed precision training
- **F1: 0.633**

### 4. Solar Weather Transformer (Extension)
- Classifies X-ray flux, proton flux, IMF Bz, solar wind events
- **Best model — F1: 0.917**

### 5. CNN-LSTM RUL Predictor
- Predicts Remaining Useful Life of spacecraft engine
- **MAE: 16.67 engine cycles**

### 6. Autonomous Decision Engine (3-Tier)
| Severity | Trigger | Action |
|---|---|---|
| 🔴 CRITICAL | MAE > threshold | Emergency subsystem isolation |
| 🟠 HIGH | MAE > 75% threshold | Stage backup sensors |
| 🟡 MEDIUM | Forecast outside safe band | Pre-emptive thermal/heating |
| 🟢 NOMINAL | All clear | Standard monitoring |

---

## 📊 Results Summary

See `reports/` directory and `plots/` for full visualisations.

| Model | Precision (Anomaly) | Recall (Anomaly) | F1 (Anomaly) |
|---|---|---|---|
| Isolation Forest | 0.67 | 0.67 | 0.667 |
| LSTM Autoencoder | 1.00 | 0.30 | 0.462 |
| Transformer AE | — | — | 0.633 |
| Solar Transformer | — | — | 0.917 |

---

## 🚀 Future Work

- Federated learning across multiple spacecraft
- On-board edge deployment (TensorFlow Lite)
- Reinforcement learning for autonomous mission control
- Multi-modal sensor fusion
- Real-time NASA telemetry API integration

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- NASA CMAPSS FD001 Dataset
- NOAA Space Weather Prediction Centre (Solar data inspiration)
- TensorFlow / Keras team
- Google Colab for GPU resources
