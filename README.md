# Explainable Machine Learning for Telecom Customer Churn Prediction

Code for the paper *Explainable Machine Learning for Telecom Customer Churn Prediction: A Comparison of Nigerian and International Benchmark Data* by Emmanuel E. Shaibu.

The study compares Logistic Regression, Random Forest, XGBoost and a multilayer perceptron on two datasets, using nested stratified cross-validation (5 folds × 2 repeats), Holm-corrected Wilcoxon signed-rank tests and SHAP explanations of the tuned XGBoost model.

## Data

- **Nigerian data:** Data Science Nigeria Telecoms Churn dataset, OpenML ID 44230. The script downloads it automatically.
- **IBM Telco data:** download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle (Telco Customer Churn) and place it next to the script.

## How to run

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib scipy
python churn_study.py
```

Results (cross-validation tables, fold scores, ROC and PR curves, confusion matrices and SHAP plots) are written to `./results/<dataset>/`.

## Environment

The analysis was run in Google Colab with Python 3.13.18, scikit-learn 1.6.1, XGBoost 3.4.1 and SHAP 0.54.1. All random processes use seed 42.

## Contact

Emmanuel E. Shaibu, shaibu.emmanuel.ekhabafe@gmail.com
