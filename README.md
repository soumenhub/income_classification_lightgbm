# Income Classification Using LightGBM

> **Data Science Masterclass — Project 12**

Binary classification predicting whether an adult earns `>50K` or `<=50K` using **LightGBM (`LGBMClassifier`)** with native `category`-dtype feature splits, `RandomizedSearchCV` tuning, early stopping on validation binary logloss, and split/gain feature importance analysis.

## Dataset Overview
- **File:** `data/adult_income_dataset.csv` (5,000 records, 14 features)
- **Positive Class (`>50K`) Rate:** 28.04%
- **Features:** `age`, `workclass`, `education`, `education_num`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `capital_gain`, `capital_loss`, `hours_per_week`, `native_country`

## Verified Model Comparison

- **Best LightGBM Hyperparameters:** `num_leaves = 15`, `max_depth = 7`, `learning_rate = 0.03`, `min_child_samples = 40`, `subsample = 0.9`, `colsample_bytree = 1.0` (`best_iteration = 220` via early stopping)
- **Top 5 Features by Gain:** `education_num`, `age`, `hours_per_week`, `capital_gain`, `occupation`

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression Baseline | 0.8000 | 0.7020 | 0.4964 | 0.5816 | 0.8434 | 0.6894 |
| **LightGBM (Native Categorical + Tuned)** | **0.8410** | **0.7553** | **0.6393** | **0.6925** | **0.9012** | **0.7797** |

## Visualizations

![ROC and PR Curve Comparison](outputs/roc_pr_comparison.png)
![LightGBM Learning Curve and Feature Gain](outputs/lightgbm_learning_and_importance.png)
![LightGBM Confusion Matrix](outputs/confusion_matrix.png)

## Project Structure

```text
├── data/adult_income_dataset.csv
├── notebooks/income_classification_lightgbm.ipynb
├── outputs/
│   ├── metrics.json
│   ├── feature_importance.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
