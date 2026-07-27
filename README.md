# Employee Attrition Prediction

A machine learning project to predict whether an employee is likely to leave a company, using the IBM HR Analytics Employee Attrition dataset. Built to practice and demonstrate classification metrics — accuracy, precision, recall, and F1 — on a real-world, class-imbalanced dataset.

## Project Motivation

Employee attrition is costly for organizations — replacing an employee involves hiring, onboarding, and lost productivity. This project explores whether HR data (satisfaction scores, income, overtime, job role, etc.) can predict which employees are at risk of leaving, and compares multiple ML models using a full metrics suite rather than accuracy alone.

## Dataset

- **Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- **Size:** 1,470 employee records, 35 features
- **Target:** `Attrition` (Yes/No) — whether the employee left the company
- **Class balance:** 83.9% stayed / 16.1% left (imbalanced)

## Approach

1. **EDA** — inspect shape, missing values, data types, and target class distribution
2. **Preprocessing** — drop uninformative columns, encode categorical features, stratified train/test split, feature scaling
3. **Modeling** — train and compare Logistic Regression, Random Forest, and Gradient Boosting
4. **Evaluation** — accuracy, precision, recall, F1, confusion matrix, ROC-AUC (per-class, since the dataset is imbalanced)

## Key Learnings So Far

- With an 84/16 class split, a model that always predicts "No" would hit 83.9% accuracy without learning anything — so accuracy alone is not a reliable metric here. Precision and recall on the minority ("left") class matter more.
- Scaling is fit on the training set only and applied to the test set, to avoid data leakage.
- `stratify=y` in the train/test split preserves the class ratio in both splits.

## Tech Stack

- Python
- pandas, numpy
- scikit-learn

## Setup

```bash
pip install pandas numpy scikit-learn

```
