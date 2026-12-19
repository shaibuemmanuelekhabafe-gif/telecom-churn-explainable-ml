"""
Customer churn study: Nigerian telecom data vs IBM Telco benchmark.

Paper: "Explainable Machine Learning for Telecom Customer Churn Prediction:
A Comparison of Nigerian and International Benchmark Data" (Emmanuel E. Shaibu)

Models:      Logistic Regression, Random Forest, XGBoost, Multilayer Perceptron
Evaluation:  nested stratified cross-validation (outer 5 folds x 2 repeats,
             inner 3-fold grid search on ROC-AUC); accuracy, precision, recall,
             F1, ROC-AUC, PR-AUC
Statistics:  two-sided Wilcoxon signed-rank tests on paired outer-fold scores,
             Holm correction across the six pairwise comparisons per metric
Explanation: SHAP (TreeExplainer) on the tuned XGBoost model, hold-out test set
Outputs:     ./results/<dataset>/...

Install:  pip install pandas numpy scipy scikit-learn xgboost shap matplotlib
Data:
  1) Nigerian data is downloaded automatically from OpenML (dataset id 44230).
  2) IBM Telco: put "WA_Fn-UseC_-Telco-Customer-Churn.csv" (Kaggle) next to this
     script. If it is missing, the same file is downloaded from IBM's GitHub.
"""

import itertools
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, classification_report)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
IBM_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
IBM_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
           "master/data/Telco-Customer-Churn.csv")
OUT_DIR = Path("results")
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}
TEST_METRICS = ["f1", "roc_auc", "pr_auc"]


# ----------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------
def load_nigerian():
    """Data Science Nigeria Telecoms Churn (OpenML id 44230).

    The downloaded file has 1,401 rows, one of them empty; dropping rows with a
    missing target leaves 1,400 customers (700 per class). 1 is treated as churn.
    """
    # target_column=None: the file has one empty row, which fetch_openml
    # refuses in a target column; it is dropped below instead.
    df = fetch_openml(data_id=44230, as_frame=True, parser="auto",
                      target_column=None).frame.copy()
    df = df.dropna(subset=["churn_status"])
    y = df["churn_status"].astype(int)
    assert set(y.unique()) <= {0, 1}, "Unexpected target values"
    X = df.drop(columns=["churn_status", "customer_id"], errors="ignore")
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype(object)
        X[c] = X[c].where(X[c].notna(), np.nan)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def load_ibm(path=IBM_PATH):
    """IBM Telco Customer Churn (7,043 customers, 19 predictors)."""
    src = path if Path(path).exists() else IBM_URL
    df = pd.read_csv(src)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    return X, y


# ----------------------------------------------------------------------------
# 2. Preprocessing and models
# ----------------------------------------------------------------------------
def build_preprocessor(X):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("oh", OneHotEncoder(handle_unknown="ignore",
                                              sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("cat", cat_pipe, cat_cols)])


def get_models(y):
    """Return {name: (classifier, param_grid)}.

    Class weights handle imbalance for LR, RF and XGBoost. XGBoost's
    scale_pos_weight is the negative/positive ratio in the full dataset.
    The MLP has no class weighting.
    """
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1,
                                   class_weight="balanced_subsample"),
            {"clf__n_estimators": [200, 400],
             "clf__max_depth": [None, 6, 12],
             "clf__min_samples_leaf": [1, 5]},
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1,
                          scale_pos_weight=pos_weight),
            {"clf__n_estimators": [200, 400],
             "clf__max_depth": [3, 5],
             "clf__learning_rate": [0.05, 0.1],
             "clf__subsample": [0.8, 1.0]},
        ),
        "MLP": (
            MLPClassifier(activation="relu", solver="adam", max_iter=500,
                          early_stopping=False, random_state=SEED),
            {"clf__hidden_layer_sizes": [(64,), (64, 32)],
             "clf__alpha": [0.0001, 0.01]},
        ),
    }


def make_search(clf, grid, X, cv_inner=3):
    pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    return GridSearchCV(pipe, grid, cv=StratifiedKFold(cv_inner, shuffle=True,
                                                      random_state=SEED),
                        scoring="roc_auc", n_jobs=-1)


# ----------------------------------------------------------------------------
# 3. Nested CV comparison (RQ1 and RQ2)
# ----------------------------------------------------------------------------
def nested_cv(X, y, models, out):
    # Same outer splits for every model, so fold scores are paired.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    rows, fold_rows = [], []
    for name, (clf, grid) in models.items():
        print(f"  Nested CV: {name}")
        res = cross_validate(make_search(clf, grid, X), X, y, cv=outer,
                             scoring=SCORING, n_jobs=1)
        row = {"model": name}
        for m in SCORING:
            s = res[f"test_{m}"]
            row[m] = f"{s.mean():.3f} ± {s.std():.3f}"
            for i, v in enumerate(s):
                fold_rows.append({"model": name, "metric": m, "fold": i,
                                  "score": v})
        rows.append(row)
    table = pd.DataFrame(rows)
    folds = pd.DataFrame(fold_rows)
    table.to_csv(out / "cv_summary.csv", index=False)
    folds.to_csv(out / "cv_fold_scores.csv", index=False)
    print(table.to_string(index=False))
    return table, folds


# ----------------------------------------------------------------------------
# 4. Wilcoxon signed-rank tests with Holm correction
# ----------------------------------------------------------------------------
def holm_adjust(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def pairwise_tests(folds, out):
    rows = []
    names = folds["model"].unique().tolist()
    for metric in TEST_METRICS:
        sub = folds[folds["metric"] == metric]
        block = []
        for a, b in itertools.combinations(names, 2):
            sa = sub[sub["model"] == a].sort_values("fold")["score"].to_numpy()
            sb = sub[sub["model"] == b].sort_values("fold")["score"].to_numpy()
            diff = sa - sb
            if np.allclose(diff, 0):
                p = 1.0
            else:
                p = wilcoxon(sa, sb, alternative="two-sided").pvalue
            block.append({"metric": metric, "model_a": a, "model_b": b,
                          "mean_diff_a_minus_b": diff.mean(), "p_raw": p})
        adj = holm_adjust([r["p_raw"] for r in block])
        for r, pa in zip(block, adj):
            r["p_holm"] = pa
            r["significant_0.05"] = pa < 0.05
        rows.extend(block)
    res = pd.DataFrame(rows)
    res.to_csv(out / "wilcoxon_holm.csv", index=False)
    print("  Wilcoxon + Holm:\n",
          res.round(4).to_string(index=False))
    return res


# ----------------------------------------------------------------------------
# 5. Hold-out test: curves, reports, SHAP (RQ3)
# ----------------------------------------------------------------------------
def shap_direction(values, shap_values):
    """Correlation between a feature's value and its SHAP value."""
    out = []
    for j in range(values.shape[1]):
        v, s = values[:, j], shap_values[:, j]
        if np.std(v) == 0 or np.std(s) == 0:
            out.append(np.nan)
        else:
            out.append(np.corrcoef(v, s)[0, 1])
    return np.array(out)


def direction_label(r):
    if np.isnan(r):
        return "no effect"
    if r > 0.3:
        return "more churn"
    if r < -0.3:
        return "less churn"
    return "mixed / non-linear"


def holdout_and_shap(X, y, models, out, dataset_name):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    fitted = {}
    for name, (clf, grid) in models.items():
        search = make_search(clf, grid, X_tr, cv_inner=5).fit(X_tr, y_tr)
        fitted[name] = search.best_estimator_
        print(f"  {name} best params: {search.best_params_}")
        rep = classification_report(y_te, fitted[name].predict(X_te),
                                    output_dict=True)
        pd.DataFrame(rep).T.to_csv(out / f"report_{name.replace(' ', '_')}.csv")
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_estimator(fitted[name], X_te, y_te, ax=ax,
                                              colorbar=False)
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name.replace(' ', '_')}.png", dpi=300)
        plt.close(fig)

    # ROC and PR curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, est in fitted.items():
        RocCurveDisplay.from_estimator(est, X_te, y_te, ax=axes[0], name=name)
        PrecisionRecallDisplay.from_estimator(est, X_te, y_te, ax=axes[1],
                                              name=name)
    axes[0].set_title(f"ROC curves ({dataset_name})")
    axes[1].set_title(f"Precision-recall curves ({dataset_name})")
    fig.tight_layout()
    fig.savefig(out / "roc_pr_curves.png", dpi=300)
    plt.close(fig)

    # SHAP on tuned XGBoost
    best = fitted["XGBoost"]
    prep, model = best.named_steps["prep"], best.named_steps["clf"]
    Xt = np.asarray(prep.transform(X_te), dtype=float)
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    shap_values = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    plt.figure()
    shap.summary_plot(shap_values, Xt, feature_names=names, show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()
    plt.figure()
    shap.summary_plot(shap_values, Xt, feature_names=names, plot_type="bar",
                      show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()
    corr = shap_direction(Xt, shap_values)
    imp = (pd.DataFrame({"feature": names,
                         "mean_abs_shap": np.abs(shap_values).mean(axis=0),
                         "value_shap_corr": corr,
                         "direction": [direction_label(r) for r in corr]})
           .sort_values("mean_abs_shap", ascending=False))
    imp.to_csv(out / "shap_importance.csv", index=False)
    print("  Top SHAP drivers:\n", imp.head(8).round(3).to_string(index=False))
    return imp


# ----------------------------------------------------------------------------
# 6. Run everything
# ----------------------------------------------------------------------------
def run(name, X, y):
    print(f"\n=== {name}: {X.shape[0]} rows, {X.shape[1]} features, "
          f"churn rate {y.mean():.1%} ===")
    out = OUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    X.assign(churn=y).describe(include="all").T.to_csv(out / "descriptives.csv")
    models = get_models(y)
    table, folds = nested_cv(X, y, models, out)
    pairwise_tests(folds, out)
    imp = holdout_and_shap(X, y, models, out, name)
    table.insert(0, "dataset", name)
    return table, imp


if __name__ == "__main__":
    print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__,
          "| XGBoost", xgboost.__version__, "| SHAP", shap.__version__)
    OUT_DIR.mkdir(exist_ok=True)
    datasets = {"Nigerian_DSN": load_nigerian(), "IBM_Telco": load_ibm()}

    tables = []
    for ds_name, (X, y) in datasets.items():
        t, _ = run(ds_name, X, y)
        tables.append(t)

    pd.concat(tables).to_csv(OUT_DIR / "summary_all.csv", index=False)
    print("\nDone. Results saved in ./results/")
