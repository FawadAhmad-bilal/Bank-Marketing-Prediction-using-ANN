# Bank Marketing Prediction using ANN

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A neural network built with TensorFlow/Keras to predict whether a bank customer will subscribe to a term deposit, based on the **UCI Bank Marketing Dataset**.

## Overview

The dataset comes from a Portuguese bank's direct marketing campaigns (phone calls). The goal is to predict the target variable `y` — whether the client subscribed to a term deposit ("yes"/"no").

## Dataset

- **Source:** UCI Bank Marketing Dataset (`bank-additional-full.csv`)
- **Original size:** 41,188 rows, 21 columns
- **After cleaning:** 41,176 rows, 38 columns (12 duplicates removed, one-hot encoding applied)
- **Class distribution:** 36,537 "no" vs 4,639 "yes" — a strongly imbalanced dataset (~11.3% positive class)

### Preprocessing

| Step | Detail |
|---|---|
| Duplicates | 12 duplicate rows removed |
| Dropped columns | `day_of_week`, `month`, `contact`, `duration`, `pdays` (leakage-prone or low-value features) |
| Encoding | One-hot encoding on `job`, `marital`, `education`, `default`, `housing`, `loan`, `poutcome` |
| Target encoding | Label encoding on `y` |
| Scaling | StandardScaler applied to all features |
| Split | 80/20 train-test split, stratified on target |

## Model Architecture

| Layer | Units | Activation | Regularization |
|---|---|---|---|
| Dense 1 | 128 | ReLU | L2 (0.001) |
| Dense 2 | 100 | ReLU | L2 (0.001) |
| Dense 3 | 80 | ReLU | L2 (0.001) |
| Dense 4 | 50 | ReLU | L2 (0.001) |
| Output | 1 | Sigmoid | — |

- **Total parameters:** 29,945
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Early Stopping:** monitored on `val_loss`, patience = 16, best weights restored
- **Batch size:** 200 | **Epochs:** up to 100 (early stopping triggered before completion)

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 89.7% |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| 0 (No) | 0.99 | 0.90 | 0.94 | 8,000 |
| 1 (Yes) | 0.17 | 0.67 | 0.27 | 236 |
| **Accuracy** | | | **0.90** | 8,236 |
| Macro Avg | 0.58 | 0.79 | 0.61 | 8,236 |
| Weighted Avg | 0.97 | 0.90 | 0.93 | 8,236 |

### Key Observation

Overall accuracy is high (89.7%), but this is largely driven by the majority class. Due to class imbalance, the minority class ("yes") suffers from low precision (0.17) despite decent recall (0.67) — the model flags many false positives while still catching most true subscribers. This is a common challenge with imbalanced marketing datasets and would benefit from techniques like class weighting, SMOTE, or threshold tuning in future iterations.

## Tech Stack

- Python, Pandas, NumPy
- TensorFlow / Keras
- Scikit-learn
- Matplotlib, Seaborn

---

*Developed by Fawad Ahmad Bilal*
