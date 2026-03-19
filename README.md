# ⚡ Electricity Theft Detection System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Flask Web App](https://img.shields.io/badge/Flask-Web%20App-black.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![ML Pipeline](https://img.shields.io/badge/ML%20Pipeline-Optimized-orange.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI/CD Status](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](#)

> **Deploying industrial-grade Machine Learning to safeguard smart grid integrity against non-technical losses.**

---

## 📌 Overview

Electricity theft represents a multi-billion dollar challenge for utilities worldwide. This project implements a **comprehensive, end-to-end Machine Learning pipeline** designed to detect anomalous consumption patterns (theft) in smart grid environments.

The system includes:
- A full **ML training pipeline** with SMOTE balancing and 7-model comparison
- A **Flask web app** for real-time predictions with multi-model comparison
- A **10-section EDA notebook** (`notebooks/EDA.ipynb`) with embedded insights for every visualization

---

## 📊 Dataset

The system is trained on the **[SGCC Electricity Theft Detection Dataset](https://www.kaggle.com/datasets/madsun/sgcc-electricity-theft-detection-dataset)**, a real-world release by the **State Grid Corporation of China**.

| Property | Value |
|---|---|
| **Total Consumers** | 42,372 (Real-world scale) |
| **Time Horizon** | 1,035 daily readings (Jan 2014 – Oct 2016) |
| **Class Distribution** | ~8.5% Theft / 91.5% Normal |
| **Feature Depth** | 1,034 consumption readings per consumer |

---

## 🏗️ System Architecture

```mermaid
graph TD
    A["Raw Smart Meter Data"] --> B["Data Ingestion Service"]
    B --> C["Feature Engineering Engine"]
    C --> D["SMOTE Class Balancing"]
    D --> E["7-Model Training & Selection"]
    E --> F["Serialized Artifacts (.pkl)"]
    G["Flask Inference API"]
    F --> G
    G --> H["Glassmorphism UI + Multi-Model Comparison"]
```

---

## 🚀 Key Technical Features

### 1. Robust Pipeline Engineering
- **Modular Design**: Individual services for ingestion, transformation, and training
- **Advanced Preprocessing**: Recursive statistical feature extraction (mean, std, max, min, zero-count)
- **Class Balancing**: Integrated **SMOTE** over-sampling to handle severe class imbalance (~8.5% thieves)

### 2. Multi-Model Comparison (7 Classifiers)
All 7 models are trained and compared simultaneously:

| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear classifier |
| Decision Tree | Interpretable tree-based model |
| Random Forest | Best ensemble for tabular data |
| AdaBoost | Boosting with decision stumps |
| Gradient Boosting | Strong sequential ensemble |
| XGBoost | High-performance gradient boosting |
| CatBoost | Handles categorical features natively |

### 3. Real-Time Prediction Portal
A premium web interface built with **Glassmorphism** design principles:
- Input: mean, std, max, min consumption + zero-reading count
- Output: Theft / Normal classification with confidence score
- **Side-by-side comparison** of all 7 model predictions via AJAX

### 4. Comprehensive EDA Notebook
`notebooks/EDA.ipynb` contains **10 fully documented sections** with **plain-language insights** below every graph:

| Section | Content |
|---|---|
| 1 | Problem Statement & Setup |
| 2 | Data Collection & Checks |
| 3 | Feature Engineering |
| 4 | Advanced EDA (Target distribution, KDE, Box plots, Pair plot, Correlation) |
| 5 | Statistical Summary & Missing Value Analysis |
| 6 | Bivariate Analysis (Scatter, Bar, Swarm plots) |
| 7 | Multivariate Analysis (PCA, Radar/Spider chart) |
| 8 | Time-Series View (Mean & Std deviation over time) |
| 9 | **Model Comparison** (All 7 models — Metrics, ROC, PR Curves, Confusion Matrices, Feature Importance, Learning Curves) |
| 10 | Final Conclusions |

> Every graph in Section 9 has a detailed markdown insight cell explaining what the chart means in plain language — no prior ML knowledge required to understand the findings.

---

## 📊 Model Evaluation & Visual Reports

### Accuracy / F1 / Recall / AUC Comparison
![Model Comparison](reports/model_comparison.png)

### ROC Curve Separability
![ROC Comparison](reports/roc_comparison.png)

### Confusion Matrix (Best Model)
![Confusion Matrix](reports/confusion_matrix.png)

### Feature Importance (Interpretability)
![Feature Importance](reports/feature_importance.png)

### SMOTE Class Balancing Effect
![SMOTE Effect](reports/smote_effect.png)

---

## 🛠️ Installation & Setup

### 1. Clone & Install
```bash
git clone https://github.com/Sagnikkundu3397/electricity-theft-detection-ml.git
cd electricity-theft-detection-ml
pip install -r requirements.txt
```

### 2. Train the Pipeline
```bash
python -c "from src.pipeline.train_pipeline import TrainPipeline; TrainPipeline().run()"
```
Or visit `http://localhost:5000/train` after launching the app.

### 3. Launch the Prediction Portal
```bash
python app.py
```
Then open **http://localhost:5000** in your browser.

---

## 📂 Project Structure

```
electricity-theft-detection-ml/
├── app.py                    # Flask web application (predict + compare endpoints)
├── requirements.txt          # All Python dependencies
├── pyrightconfig.json        # VS Code / Pylance configuration
│
├── src/
│   ├── components/           # Core ML components
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
│
├── notebooks/
│   └── EDA.ipynb             # Complete 10-section EDA with insights
│
├── templates/                # Flask HTML templates (Glassmorphism UI)
│   ├── index.html
│   ├── predict.html
│   └── train_result.html
│
├── reports/                  # Auto-generated PNG reports from EDA
│   ├── model_comparison.png
│   ├── roc_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── smote_effect.png
│
└── data/
    └── raw/                  # SGCC dataset (not tracked in git)
```

---

## 📜 License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
