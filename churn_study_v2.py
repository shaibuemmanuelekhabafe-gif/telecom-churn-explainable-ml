"""
Customer churn study: Nigerian telecom data vs IBM Telco benchmark (version 2).

Changes from version 1:
  1. Models are compared with the Nadeau-Bengio corrected resampled t-test,
     which allows for overlapping training sets (was: Wilcoxon signed-rank).
  2. XGBoost's scale_pos_weight is computed inside each training fold
     (was: from the full dataset).
  3. customer_tenure_in_month is dropped: it duplicates network_age.
  4. Metrics are reported at the 0.5 threshold and at a threshold chosen by F1
     inside each outer training set, so the unweighted MLP is compared fairly.
  5. SHAP importance and direction are computed on all 10 outer test folds, with
     rank stability, not on one hold-out split.
  6. SHAP dependence plots are drawn for the top numeric features.
  7. Category counts are saved, so odd levels (e.g. "0") are visible.
  8. Two robustness checks on the Nigerian data: without total spend, and
     without customers whose spend lies in a range that holds only one class.

Paper: "Explainable Machine Learning for Telecom Customer Churn Prediction:
A Comparison of Nigerian and International Benchmark Data" (Emmanuel E. Shaibu)

Models:      Logistic Regression, Random Forest, XGBoost, Multilayer Perceptron
Evaluation:  nested stratified cross-validation (outer 5 folds x 2 repeats,
             inner 3-fold grid search on ROC-AUC); accuracy, precision, recall,
             F1, ROC-AUC, PR-AUC
Statistics:  corrected resampled t-tests on paired outer-fold scores,
             Holm correction across the six pairwise comparisons per metric
Explanation: SHAP (TreeExplainer) on the tuned XGBoost model of each outer fold
Outputs:     ./results_v2/<dataset>/...

Install:  pip install pandas numpy scipy scikit-learn xgboost shap matplotlib
Data:
  1) Nigerian data is downloaded automatically from OpenML (dataset id 44230),
     unless a copy named "nigerian_churn.csv" is next to this script.
  2) IBM Telco: put "WA_Fn-UseC_-Telco-Customer-Churn.csv" (Kaggle) next to this
     script. If it is missing, the same file is downloaded from IBM's GitHub.
Run:      python churn_study_v2.py            (all four analyses)
          python churn_study_v2.py IBM_Telco  (one dataset)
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
from scipy.stats import t as t_dist
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score, average_precision_score,
                             classification_report, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_val_score,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
IBM_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
IBM_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
           "master/data/Telco-Customer-Churn.csv")
OUT_DIR = Path("results_v2")
NIGERIAN_PATH = "nigerian_churn.csv"
N_SPLITS, N_REPEATS = 5, 2
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
           "accuracy_tuned", "precision_tuned", "recall_tuned", "f1_tuned"]
TEST_METRICS = ["f1", "f1_tuned", "roc_auc", "pr_auc"]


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
    if Path(NIGERIAN_PATH).exists():
        df = pd.read_csv(NIGERIAN_PATH)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    else:
        df = fetch_openml(data_id=44230, as_frame=True, parser="auto",
                          target_column=None).frame.copy()
    df = df.dropna(subset=["churn_status"])
    y = df["churn_status"].astype(int)
    assert set(y.unique()) <= {0, 1}, "Unexpected target values"
    r = df["network_age"].corr(df["customer_tenure_in_month"])
    print(f"Correlation of network_age and customer_tenure_in_month: {r:.6f}")
    X = df.drop(columns=["churn_status", "customer_id",
                         "customer_tenure_in_month"], errors="ignore")
    for c in X.select_dtypes(exclude="number").columns:
        X[c] = X[c].astype(object)
        X[c] = X[c].where(X[c].notna(), np.nan)
    return X.reset_index(drop=True), y.reset_index(drop=True)


SPEND = "total_spend_in_months_1_and_2_of_2017"


def load_nigerian_no_spend():
    """Robustness check A: the Nigerian data without the total-spend column."""
    X, y = load_nigerian()
    return X.drop(columns=[SPEND]), y


def load_nigerian_no_gaps():
    """Robustness check B: drop customers whose spend lies in a one-class gap.

    No churner has a total spend between about 225 and 608, and no non-churner
    between about 1,270 and 3,563. In those ranges spend alone gives the label,
    which suggests an artefact of how the public sample was drawn.
    """
    X, y = load_nigerian()
    churn, stay = X.loc[y == 1, SPEND], X.loc[y == 0, SPEND]
    gap1 = X[SPEND].gt(churn[churn < 400].max()) & X[SPEND].lt(churn[churn > 400].min())
    gap2 = X[SPEND].gt(stay[stay < 2400].max()) & X[SPEND].lt(stay[stay > 2400].min())
    print(f"Customers in one-class spend gaps: {gap1.sum()} (all stay), "
          f"{gap2.sum()} (all churn)")
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=SEED)
    tree = DecisionTreeClassifier(max_leaf_nodes=5, min_samples_leaf=10,
                                  random_state=SEED)
    auc = cross_val_score(tree, X[[SPEND]], y, cv=cv, scoring="roc_auc")
    print(f"Five-leaf tree on total spend alone: ROC-AUC {auc.mean():.3f}")
    keep = ~(gap1 | gap2)
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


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


class FoldWeightedXGB(XGBClassifier):
    """XGBoost whose scale_pos_weight comes from the data it is fitted on."""

    def fit(self, X, y, **kwargs):
        y = np.asarray(y)
        self.set_params(scale_pos_weight=float((y == 0).sum())
                        / max(int((y == 1).sum()), 1))
        return super().fit(X, y, **kwargs)


def get_models():
    """Return {name: (classifier, param_grid)}.

    Class weights handle imbalance for LR, RF and XGBoost. XGBoost's
    scale_pos_weight is the negative/positive ratio of each training fold.
    The MLP has no class weighting, so tuned-threshold metrics are also given.
    """
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1,
                                   class_weight="balanced_subsample"),
            {"clf__n_estimators": [200, 400],
             "clf__max_depth": [None, 6, 12],
             "clf__min_samples_leaf": [1, 5]},
        ),
        "XGBoost": (
            FoldWeightedXGB(eval_metric="logloss", random_state=SEED, n_jobs=1),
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
def best_f1_threshold(y, prob):
    """Probability threshold with the highest F1."""
    prec, rec, thr = precision_recall_curve(y, prob)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def score_fold(y, prob, threshold):
    out = {"roc_auc": roc_auc_score(y, prob),
           "pr_auc": average_precision_score(y, prob)}
    for suffix, cut in (("", 0.5), ("_tuned", threshold)):
        pred = (prob >= cut).astype(int)
        out["accuracy" + suffix] = accuracy_score(y, pred)
        out["precision" + suffix] = precision_score(y, pred, zero_division=0)
        out["recall" + suffix] = recall_score(y, pred)
        out["f1" + suffix] = f1_score(y, pred)
    return out


def nested_cv(X, y, models, out):
    """Return the summary table, fold scores and the 10 tuned XGBoost models."""
    outer = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                    random_state=SEED)
    splits = list(outer.split(X, y))  # same splits for all models: paired scores
    fold_rows, info, xgb_fits = [], [], []
    for name, (clf, grid) in models.items():
        print(f"  Nested CV: {name}", flush=True)
        for i, (tr, te) in enumerate(splits):
            X_tr, y_tr = X.iloc[tr], y.iloc[tr]
            search = make_search(clf, grid, X_tr).fit(X_tr, y_tr)
            # The threshold uses out-of-fold predictions on the training set only.
            inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
            oof = cross_val_predict(search.best_estimator_, X_tr, y_tr, cv=inner,
                                    method="predict_proba", n_jobs=-1)[:, 1]
            thr = best_f1_threshold(y_tr, oof)
            prob = search.predict_proba(X.iloc[te])[:, 1]
            scores = score_fold(y.iloc[te], prob, thr)
            fold_rows += [{"model": name, "metric": m, "fold": i,
                           "score": scores[m]} for m in METRICS]
            info.append({"model": name, "fold": i, "threshold": thr,
                         **search.best_params_})
            if name == "XGBoost":
                xgb_fits.append((te, search.best_estimator_))
        pd.DataFrame(fold_rows).to_csv(out / "cv_fold_scores.csv", index=False)
        pd.DataFrame(info).to_csv(out / "cv_fold_settings.csv", index=False)
    folds = pd.DataFrame(fold_rows)
    rows = []
    for name in models:
        row = {"model": name}
        for m in METRICS:
            s = folds.query("model == @name and metric == @m")["score"]
            row[m] = f"{s.mean():.3f} ± {s.std(ddof=0):.3f}"
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "cv_summary.csv", index=False)
    print(table.T.to_string(header=False))
    return table, folds, xgb_fits


# ----------------------------------------------------------------------------
# 4. Corrected resampled t-tests (Nadeau and Bengio, 2003) with Holm correction
# ----------------------------------------------------------------------------
def corrected_ttest(diff, test_train_ratio=1 / (N_SPLITS - 1)):
    """Two-sided corrected resampled t-test on paired fold differences.

    The variance is inflated by n_test/n_train because the training sets of
    different folds overlap.
    """
    d = np.asarray(diff, dtype=float)
    n, var = len(d), np.var(d, ddof=1)
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (np.inf, 0.0)
    t = d.mean() / np.sqrt(var * (1 / n + test_train_ratio))
    return t, 2 * t_dist.sf(abs(t), df=n - 1)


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
            t, p = corrected_ttest(diff)
            block.append({"metric": metric, "model_a": a, "model_b": b,
                          "mean_diff_a_minus_b": diff.mean(), "t": t, "p_raw": p})
        adj = holm_adjust([r["p_raw"] for r in block])
        for r, pa in zip(block, adj):
            r["p_holm"] = pa
            r["significant_0.05"] = pa < 0.05
        rows.extend(block)
    res = pd.DataFrame(rows)
    res.to_csv(out / "corrected_ttest_holm.csv", index=False)
    print("  Corrected t-test + Holm:\n",
          res.round(4).to_string(index=False))
    return res


# ----------------------------------------------------------------------------
# 5. Hold-out curves, and SHAP over the outer folds (RQ3)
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


def holdout_curves(X, y, models, out, dataset_name):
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


def shap_over_folds(X, xgb_fits, out):
    """SHAP on each outer test fold, summarised per original variable level."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    per_fold, pooled = [], []
    for i, (te, est) in enumerate(xgb_fits):
        prep, model = est.named_steps["prep"], est.named_steps["clf"]
        Xt = np.asarray(prep.transform(X.iloc[te]), dtype=float)
        names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
        sv = shap.TreeExplainer(model).shap_values(Xt)
        fr = pd.DataFrame({"feature": names, "fold": i,
                           "mean_abs_shap": np.abs(sv).mean(axis=0),
                           "value_shap_corr": shap_direction(Xt, sv)})
        fr["rank"] = fr["mean_abs_shap"].rank(ascending=False)
        per_fold.append(fr)
        if i < N_SPLITS:  # first repeat: each customer appears exactly once
            pooled.append((te, pd.DataFrame(sv, columns=names),
                           pd.DataFrame(Xt, columns=names)))
    per_fold = pd.concat(per_fold)
    per_fold.to_csv(out / "shap_by_fold.csv", index=False)
    g = per_fold.groupby("feature")
    imp = pd.DataFrame({
        "mean_abs_shap": g["mean_abs_shap"].mean(),
        "sd_across_folds": g["mean_abs_shap"].std(),
        "rank_min": g["rank"].min(), "rank_max": g["rank"].max(),
        "folds_in_top5": g["rank"].apply(lambda r: int((r <= 5).sum())),
        "value_shap_corr": g["value_shap_corr"].mean(),
        "corr_min": g["value_shap_corr"].min(),
        "corr_max": g["value_shap_corr"].max(),
    }).sort_values("mean_abs_shap", ascending=False)
    imp["direction"] = [direction_label(r) for r in imp["value_shap_corr"]]
    imp = imp.reset_index()
    imp.to_csv(out / "shap_stability.csv", index=False)
    print("  SHAP over the 10 outer test folds:\n",
          imp.head(10).round(3).to_string(index=False))

    order = np.concatenate([p[0] for p in pooled])
    sv = pd.concat([p[1] for p in pooled], ignore_index=True).fillna(0)
    xt = pd.concat([p[2] for p in pooled], ignore_index=True).fillna(0)
    plt.figure()
    shap.summary_plot(sv.to_numpy(), xt.to_numpy(), feature_names=list(sv.columns),
                      show=False)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Dependence plots in original units for the top numeric features (not 0/1)
    top = [f for f in imp["feature"]
           if f in num_cols and X[f].nunique() > 10][:4]
    raw = X.iloc[order].reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, f in zip(axes.ravel(), top):
        ax.scatter(raw[f], sv[f], s=8, alpha=0.4, color="#2a6fbb", linewidths=0)
        ax.axhline(0, color="0.5", lw=0.8)
        if raw[f].min() >= 0 and raw[f].max() > 20 * max(raw[f].median(), 1e-9):
            ax.set_xscale("symlog")
            ax.set_xlim(left=-0.5)
        ax.set_xlabel(f)
        ax.set_ylabel("SHAP value (log-odds of churn)")
    for ax in axes.ravel()[len(top):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "shap_dependence.png", dpi=300)
    plt.close(fig)

    # Mean SHAP value by decile of each top feature (numbers behind the plots)
    rows = []
    for f in top:
        bins = pd.qcut(raw[f], 10, duplicates="drop")
        for b, idx in raw.groupby(bins, observed=True).groups.items():
            rows.append({"feature": f, "from": b.left, "to": b.right,
                         "customers": len(idx),
                         "mean_shap": sv.loc[idx, f].mean()})
    pd.DataFrame(rows).to_csv(out / "shap_by_decile.csv", index=False)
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
    cats = X.select_dtypes(exclude="number").columns
    if len(cats):
        counts = pd.concat([pd.DataFrame({"churn": y}).groupby(
            X[c].fillna("(missing)").astype(str))["churn"].agg(["size", "mean"])
            .rename_axis("level").reset_index().assign(variable=c)
            for c in cats])
        counts = counts.rename(columns={"size": "customers",
                                        "mean": "churn_rate"})
        counts[["variable", "level", "customers", "churn_rate"]].to_csv(
            out / "category_counts.csv", index=False)
    models = get_models()
    table, folds, xgb_fits = nested_cv(X, y, models, out)
    pairwise_tests(folds, out)
    shap_over_folds(X, xgb_fits, out)
    holdout_curves(X, y, models, out, name)
    table.insert(0, "dataset", name)
    return table


if __name__ == "__main__":
    print("Python", sys.version.split()[0], "| scikit-learn", sklearn.__version__,
          "| XGBoost", xgboost.__version__, "| SHAP", shap.__version__)
    OUT_DIR.mkdir(exist_ok=True)
    loaders = {"Nigerian_DSN": load_nigerian, "IBM_Telco": load_ibm,
               "Nigerian_no_spend": load_nigerian_no_spend,
               "Nigerian_no_gaps": load_nigerian_no_gaps}
    chosen = sys.argv[1:] or list(loaders)

    tables = []
    for ds_name in chosen:
        X, y = loaders[ds_name]()
        tables.append(run(ds_name, X, y))

    pd.concat(tables).to_csv(OUT_DIR / "summary_all.csv", index=False)
    print("\nDone. Results saved in ./results_v2/")
