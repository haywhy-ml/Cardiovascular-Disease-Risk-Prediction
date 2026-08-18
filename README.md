# Cardiovascular Disease Risk Prediction

Predicting cardiovascular disease risk from lifestyle and health survey data (BRFSS-style, ~300K records), built as a data science capstone during my SIWES internship.

**[Kaggle Notebook](https://www.kaggle.com/code/ibrahimamoo/cardiovascular-disease-risk-prediction)**

## Overview

This project predicts `Heart_Disease` (Yes/No) from 18 lifestyle, demographic, and health features. The core challenge: the target is heavily imbalanced (~8% positive), which makes naive approaches (accuracy-optimized models, resampling applied outside cross-validation) silently fail while still reporting impressive-looking numbers.

## What's in here

- Full EDA across 8 sections: target distribution, demographics, body metrics, lifestyle factors, comorbidities, feature correlations, data quality, and an engineered age feature
- Feature engineering: `Comorbidity_Count`, `Age_Mid`, clinical BMI bands
- Categorical encoding: ordinal maps where a real order exists (`General_Health`, `Checkup`), one-hot where it doesn't (`Diabetes`, since gestational diabetes isn't ordinally "between" pre-diabetes and confirmed diabetes)
- Hyperparameter search with Optuna across LightGBM and HistGradientBoosting, with SMOTE nested inside cross-validation folds (not applied globally) to avoid resampling leakage
- Model evaluation on a held-out test set: ROC-AUC, Average Precision, confusion matrix, precision-recall curve, and threshold tuning (moved off the default 0.5 cutoff to prioritize recall in a screening context)

## Key results

| Metric | Score |
|---|---|
| ROC-AUC (test) | 0.83 |
| Average Precision (test) | 0.29 |
| Recall at tuned threshold (0.15) | ~0.64 |
| Precision at tuned threshold (0.15) | ~0.24 |

The default 0.5 threshold caught only ~8% of true heart disease cases despite 92% overall accuracy — a textbook symptom of an imbalanced target. Tuning the threshold to 0.15 raised recall to ~64%, a deliberate trade-off appropriate for a screening tool, where missing a true case is costlier than an unnecessary follow-up.

## What I got wrong first, and fixed

- **Target leakage**: an engineered `Heart_Disease_Num` column (a numeric copy of the target) was accidentally left in the feature matrix, producing near-perfect scores across every model. Dropped it and re-validated.
- **Metric leakage**: optimizing for accuracy on an 8%-imbalanced target rewarded a model that predicted "No" for everyone — 92% accuracy, 0% recall. Switched to Average Precision (PR-AUC), which can't be gamed the same way.
- **Sampling leakage**: SMOTE was originally applied once on the full training set before cross-validation, letting synthetic points leak across folds and inflating F1 to ~0.95. Moved SMOTE inside an `imblearn` pipeline so it's refit per fold — the honest score dropped to ~0.28–0.30, which is the real number.

## Repo structure

```
.
├── notebooks/
│   └── cardiovascular-disease-risk-prediction.ipynb
├── models/
│   └── cvd_best_model.pkl
├── requirements.txt
└── README.md
```

## Dataset

[Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) (Kaggle, BRFSS-derived).

## Tech stack

pandas, scikit-learn, imbalanced-learn, LightGBM, Optuna, matplotlib, seaborn

## Author

Ibrahim Amoo Ayomide ([@haywhy-ml](https://github.com/haywhy-ml)) — Computer Science, University of Ilorin
