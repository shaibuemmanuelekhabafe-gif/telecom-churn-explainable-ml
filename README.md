# Explainable Machine Learning for Telecom Customer Churn Prediction

Code for the paper *Explainable Machine Learning for Telecom Customer Churn Prediction: A Comparison of Nigerian and International Benchmark Data* by Emmanuel E. Shaibu.

The study compares Logistic Regression, Random Forest, XGBoost and a multilayer perceptron on two datasets. It uses nested stratified cross-validation (5 folds × 2 repeats), corrected resampled t-tests (Nadeau and Bengio, 2003) with Holm correction, and SHAP explanations of the tuned XGBoost models.

## Main finding

The public Nigerian file has two ranges of total spend that contain only one class. They cover 344 of the 1,400 customers (24.6%). Without these customers, XGBoost's ROC-AUC lead over Logistic Regression falls from 0.176 to 0.037.

## Files

- `churn_study_v2.py`: the code for the current version of the paper.
- `churn_study.py`: the code for the first version, kept for reference. Its results are out of date.

## Data

- **Nigerian data:** Data Science Nigeria Telecoms Churn dataset, OpenML ID 44230. The script downloads it automatically.
- **IBM Telco data:** the script downloads it automatically from IBM's public GitHub repository.

## How to run

```bash
pip install pandas numpy scipy scikit-learn xgboost shap matplotlib
python churn_study_v2.py
```

To run one analysis only, add its name:

```bash
python churn_study_v2.py Nigerian_DSN        # full Nigerian data
python churn_study_v2.py Nigerian_no_spend   # check A: without total spend
python churn_study_v2.py Nigerian_no_gaps    # check B: without the one-class spend ranges
python churn_study_v2.py IBM_Telco           # IBM Telco data
```

Results are written to `./results_v2/<dataset>/`. The full run can take 30 minutes or more.

## Environment

Python 3.13.18, scikit-learn 1.6.1, XGBoost 3.4.1 and SHAP 0.54.1. All random processes use seed 42. Other versions may give slightly different results.

## Contact

Emmanuel E. Shaibu, shaibu.emmanuel.ekhabafe@gmail.com
