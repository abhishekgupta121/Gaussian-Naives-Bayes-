# 🏦 Bank Customer Attrition — ML Analytics Dashboard

> A dashing, dark-themed **Streamlit** web app for exploring, evaluating, and deploying a **Gaussian Naive Bayes** customer churn prediction model — built for the Bank Churners dataset.

---

## 📸 Dashboard Preview

```
┌──────────────────────────────────────────────────────────────────┐
│  🏦  Bank Customer Attrition Dashboard                           │
│  Gaussian Naive Bayes · Binary Classification · 22 Features      │
│  ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐        │
│  │ Acc  │ │  F1  │ │ Prec │ │ Rec  │ │ AUC  │ │ CV   │        │
│  │ 89%  │ │ 87%  │ │ 88%  │ │ 86%  │ │ 0.92 │ │ 88%  │        │
│  └──────┘ └──────┘ └──────┘ └──────┘ └──────┘ └──────┘        │
│  📊 Overview | 🔬 Diagnostics | 🧬 Intelligence | 🎯 Predict     │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model](#model)
- [Installation](#installation)
- [Usage](#usage)
- [Dashboard Tabs](#dashboard-tabs)
- [Feature Intelligence Deep-Dive](#feature-intelligence-deep-dive)
- [Configuration & Sidebar Controls](#configuration--sidebar-controls)
- [Dependencies](#dependencies)
- [Known Issues & Fixes](#known-issues--fixes)
- [Future Improvements](#future-improvements)

---

## Overview

This project delivers a **production-quality analytics dashboard** for a pre-trained **Gaussian Naive Bayes** model that predicts bank customer churn (attrition). It lets data scientists, analysts, and business stakeholders:

- Evaluate model performance end-to-end with visual diagnostics
- Understand *why* the model predicts what it predicts through feature intelligence
- Make **real-time live predictions** by adjusting customer profile sliders
- Explore the underlying data distribution interactively

The UI is built with a deep-navy **fintech design language** — dark backgrounds, electric-blue / coral-red / teal-green accents — and renders beautifully in both light and dark OS modes.

---

## Features

### 📊 Overview Tab
- **6 KPI cards** — Accuracy, F1 Score, Precision, Recall, ROC-AUC, CV Mean
- **Confusion Matrix** heatmap with TN / FP / FN / TP annotations
- **Cross-Validation bar chart** with mean line and ±1σ band
- **Learning Curve** with shaded confidence intervals for training vs validation
- **Class distribution pie charts** — Actual vs Predicted labels
- **Score separation histogram** — P(Attrited) density by true class

### 🔬 Model Diagnostics Tab
- **ROC Curve** with AUC for the Attrited class
- **Precision-Recall Curve** with average precision score
- **Per-class classification report** bar chart (Precision / Recall / F1)
- Styled **classification report table** with gradient colouring
- **Probability calibration curve** showing model reliability

### 🧬 Feature Intelligence Tab *(10 visualisations)*
- Smart **KPI chips** — top-3 discriminating features at a glance
- Gradient **KL Divergence bar chart** (top-15 features)
- **Group pie chart** — KL power split across Transaction / Account / Financial / Demographic groups
- **Signed delta bar chart** (Existing – Attrited means, green/red)
- **Direction donut chart** — how many features lean toward each class
- **RdYlGn heatmap** of normalised feature means per class
- **Radar / Spider chart** for top-10 features per class profile
- **2×4 Gaussian likelihood grid** with class mean markers and KL badges
- **Grouped std-deviation bar** for top-12 features
- **KL importance-share pie** — top-8 features vs rest
- Full **sortable discriminability table** with all metrics

### 🎯 Live Prediction Tab
- Demographic sliders: Age, Gender, Dependents, Education, Marital Status, Income
- Account sliders: Card Category, Months on Book, Relationship Count, Inactivity, Contacts, Credit Limit
- Transaction sliders: Revolving Balance, Open-to-Buy, Amount Change Q4/Q1, Trans Amount, Trans Count, Utilization Ratio
- **Real-time risk badge** — colour-coded confidence (green / amber / red)
- **Attrition risk progress bar**
- **Horizontal probability breakdown** chart
- **Contextual insight panel** — retention advice or loyalty confirmation

### 📂 Data Explorer Tab
- Dataset-level KPI cards (total records, feature count, class counts)
- **Class distribution bar chart**
- Per-feature **histogram by class + box plot** (user-selectable)
- **Correlation heatmap** for top-15 numeric features
- Raw data table (first 100 rows)
- **CSV download** button

---

## Project Structure

```
bank-churn-dashboard/
│
├── bank_churn_dashboard.py      # Main Streamlit application
├── Gaussian_Naive_Bayes.pkl     # Pre-trained GaussianNB model (joblib format)
├── README.md                    # This file
│
└── requirements.txt             # Python dependencies
```

---

## Dataset

The model is trained on the **BankChurners** dataset (publicly available on Kaggle).

| Property | Value |
|---|---|
| Source | Kaggle — Credit Card Customers |
| Rows | ~10,101 customers |
| Target | `Attrition_Flag` (binary) |
| Classes | `Attrited Customer` · `Existing Customer` |
| Class ratio | ~16% Attrited / ~84% Existing (imbalanced) |

### Feature List (22 features)

| # | Feature | Description |
|---|---|---|
| 1 | `CLIENTNUM` | Unique customer identifier |
| 2 | `Customer_Age` | Customer's age in years |
| 3 | `Gender` | 0 = Male, 1 = Female |
| 4 | `Dependent_count` | Number of dependents |
| 5 | `Education_Level` | 1 (Uneducated) → 6 (Doctorate) |
| 6 | `Marital_Status` | 1 = Married, 2 = Single, 3 = Divorced |
| 7 | `Income_Category` | 1 (<$40K) → 5 (>$120K) |
| 8 | `Card_Category` | 0 = Blue, 1 = Silver, 2 = Gold, 3 = Platinum |
| 9 | `Months_on_book` | Months the customer has been with the bank |
| 10 | `Total_Relationship_Count` | Number of products held |
| 11 | `Months_Inactive_12_mon` | Inactive months in last 12 months |
| 12 | `Contacts_Count_12_mon` | Number of contacts in last 12 months |
| 13 | `Credit_Limit` | Credit limit on the card |
| 14 | `Total_Revolving_Bal` | Total revolving balance |
| 15 | `Avg_Open_To_Buy` | Average open-to-buy credit line |
| 16 | `Total_Amt_Chng_Q4_Q1` | Change in transaction amount Q4 vs Q1 |
| 17 | `Total_Trans_Amt` | Total transaction amount (last 12 months) |
| 18 | `Total_Trans_Ct` | Total transaction count (last 12 months) |
| 19 | `Total_Ct_Chng_Q4_Q1` | Change in transaction count Q4 vs Q1 |
| 20 | `Avg_Utilization_Ratio` | Average card utilization ratio |
| 21 | `NB_Classifier_Score_1` | Naive Bayes probability score (Attrited) |
| 22 | `NB_Classifier_Score_2` | Naive Bayes probability score (Existing) |

---

## Model

| Property | Detail |
|---|---|
| Algorithm | Gaussian Naive Bayes (`sklearn.naive_bayes.GaussianNB`) |
| Serialisation | `joblib` (`.pkl` format) |
| scikit-learn version trained | 1.6.1 |
| Classes | `['Attrited Customer', 'Existing Customer']` |
| Training class distribution | 1,300 Attrited · 6,801 Existing |
| Class prior | Attrited: 16.05% · Existing: 83.95% |
| `var_smoothing` | 1e-9 (default) |
| Top discriminating features | `Total_Trans_Amt`, `Total_Revolving_Bal`, `Total_Trans_Ct` |

The model uses **symmetric KL divergence** between per-class Gaussian distributions as a feature importance proxy — features with higher KL scores separate the two classes more cleanly.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/bank-churn-dashboard.git
cd bank-churn-dashboard
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit scikit-learn seaborn matplotlib joblib scipy numpy pandas
```

### 4. Place the model file

Put `Gaussian_Naive_Bayes.pkl` in the **same directory** as `bank_churn_dashboard.py`:

```
bank-churn-dashboard/
├── bank_churn_dashboard.py
└── Gaussian_Naive_Bayes.pkl   ← here
```

---

## Usage

```bash
streamlit run bank_churn_dashboard.py
```

The app opens at **http://localhost:8501** in your browser.

### Loading your model

The app loads the model in this priority order:

1. **File uploader** — drag & drop any `.pkl` or `.joblib` file in the sidebar
2. **Local path** — auto-detects `Gaussian_Naive_Bayes.pkl` in the project folder
3. **Fallback** — trains a fresh GaussianNB on synthetic data if no model is found

---

## Dashboard Tabs

### Tab 1 — 📊 Overview
High-level performance snapshot. Best starting point for any stakeholder review.

### Tab 2 — 🔬 Model Diagnostics
Technical evaluation: ROC, Precision-Recall, calibration, per-class metrics. Ideal for data scientists validating model quality.

### Tab 3 — 🧬 Feature Intelligence
10-chart deep-dive into what the model has learned about each feature. Answers: *"Which features drive churn predictions?"*

### Tab 4 — 🎯 Live Prediction
Interactive customer profile builder. Adjust any combination of 18 input sliders and see the churn risk update instantly.

### Tab 5 — 📂 Data Explorer
Explore the dataset: distributions, correlations, raw rows, and download the data as CSV.

---

## Feature Intelligence Deep-Dive

The Feature Intelligence tab is the centrepiece of this dashboard. It uses **symmetric KL divergence** between the two per-class Gaussian distributions as a model-native importance score:

$$D_{KL}^{sym}(P \| Q) = \frac{D_{KL}(P \| Q) + D_{KL}(Q \| P)}{2}$$

Where $P$ = Attrited class Gaussian, $Q$ = Existing class Gaussian, per feature.

### Visualisations at a glance

| Chart | What it shows |
|---|---|
| KPI chips | Top-3 most discriminating features by name + KL score |
| Gradient KL bar | Top-15 features ranked by discriminability |
| Group pie | Share of total KL power by feature category |
| Delta bar | Which direction each feature shifts between classes |
| Direction donut | Count of features favouring each class |
| Heatmap | Normalised mean value per class, all features |
| Radar chart | Class profile for top-10 features — shape difference = discrimination |
| Gaussian grid | 8 likelihood curves showing class overlap per feature |
| Std-deviation bar | Spread / uncertainty per class for top-12 features |
| KL importance pie | Top-8 feature share vs all others |
| Discriminability table | Full ranked table with means, stds, KL, importance score |

---

## Configuration & Sidebar Controls

| Control | Default | Description |
|---|---|---|
| Model file upload | — | Upload any `.pkl` / `.joblib` GaussianNB model |
| Test Split | 20% | Fraction of synthetic data held out for evaluation |
| CV Folds | 5 | Number of cross-validation folds (3–10) |
| Synthetic dataset size | 2,000 | Rows of synthetic data generated for evaluation plots |

> **Note:** The sidebar's synthetic data is used for **evaluation charts only**. The uploaded model's learned parameters (means, variances, priors) are always used directly in Feature Intelligence and Live Prediction tabs.

---

## Dependencies

```
streamlit>=1.32.0
scikit-learn>=1.4.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.13.0
joblib>=1.3.0
scipy>=1.11.0
```

Full pinned versions:

```
# requirements.txt
streamlit==1.35.0
scikit-learn==1.4.2
numpy==1.26.4
pandas==2.2.2
matplotlib==3.8.4
seaborn==0.13.2
joblib==1.4.2
scipy==1.13.0
```

---

## Known Issues & Fixes

### ❌ `AttributeError: 'numpy.ndarray' object has no attribute 'ptp'`

**Cause:** `ndarray.ptp()` was removed in **NumPy 2.0**.

**Fix applied** in `bank_churn_dashboard.py` line ~633:

```python
# ❌ Old (broken on NumPy 2.0+)
theta.ptp(0, keepdims=True)

# ✅ Fixed
theta.max(0, keepdims=True) - theta.min(0, keepdims=True)
```

### ⚠️ `InconsistentVersionWarning` when loading model

**Cause:** The `.pkl` was saved with scikit-learn 1.6.1 but you're running a newer version.

**Impact:** Usually harmless for GaussianNB. The warning is suppressed with `warnings.filterwarnings("ignore")`.

**Fix:** Re-train and re-save the model with your current scikit-learn version if you see unexpected prediction results.

### ⚠️ Calibration curve fails with small dataset

**Cause:** `calibration_curve` requires enough samples per bin.

**Fix:** Increase the synthetic dataset size in the sidebar to ≥ 1,000.

---

## Future Improvements

- [ ] Upload a real **CSV dataset** alongside the model for true evaluation (instead of synthetic data)
- [ ] Add **SHAP values** for per-prediction explainability
- [ ] Export prediction results as a **PDF report**
- [ ] Support **multi-class** Naive Bayes models (MultinomialNB, BernoulliNB)
- [ ] Add **threshold tuning slider** to trade off Precision vs Recall
- [ ] Batch prediction — upload a CSV of customers, get churn scores back
- [ ] Deploy to **Streamlit Community Cloud** (one-click sharing)

---

## License

MIT License — free to use, modify, and distribute.

---

## Author

Built with ❤️ using **Streamlit**, **scikit-learn**, **Matplotlib**, and **Seaborn**.

```
Model   : Gaussian Naive Bayes
Dataset : BankChurners (Credit Card Customers)
UI      : Streamlit + custom dark fintech CSS
Charts  : Matplotlib · Seaborn
```