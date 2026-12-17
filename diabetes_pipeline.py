"""Diabetes screening: cleaning, EDA, model training and evaluation.

Usage: python diabetes_pipeline.py [input.xlsx] [output_folder]
Needs: pandas openpyxl numpy matplotlib scikit-learn xgboost
Optimised metric: F2 (recall counts for more than precision).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, fbeta_score, make_scorer,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, TunedThresholdClassifierCV,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# ======================================================================
# 1. Data cleaning
# ======================================================================
COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigree", "Age", "Outcome"]
FEATURES = COLUMNS[:-1]

MISSING_TOKENS = {"", "?", "n/a", "na", "nan", "null", "none", "missing"}
SENTINELS = {-999}
UNITS = re.compile(r"\s*(mg/dl|mmhg|kg/m2|mu u/ml)$")
OUTCOMES = {"1": 1, "yes": 1, "true": 1, "pos": 1, "positive": 1,
            "0": 0, "no": 0, "false": 0, "neg": 0, "negative": 0}

# A zero in these columns cannot come from a living patient
ZERO_IMPOSSIBLE = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
AGE_RANGE = (1, 120)  # years


def load(path):
    """Read the sheet, locating the header row (there is a blank row above it)."""
    raw = pd.read_excel(path, header=None, dtype=object, keep_default_na=False)
    header = next(i for i, row in raw.iterrows()
                  if str(row.iloc[0]).strip().lower().startswith("pregnan"))
    df = raw.iloc[header + 1:].copy()
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {df.shape[1]}")
    df.columns = COLUMNS
    return df.reset_index(drop=True)


def normalise(value):
    """Lower-case text with surrounding spaces and quotes removed."""
    return str(value).strip().strip("\"'").strip().lower()


def parse_number(value, stats):
    """Return (number or NaN). Counts each repair in `stats`."""
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if text.startswith(('"', "'")):
            stats["quotes removed"] += 1
        text = normalise(text)

        if text in MISSING_TOKENS:
            stats["missing words/blanks -> NaN"] += 1
            return np.nan
        if text == "zero":
            stats["word 'zero' -> 0"] += 1
            return 0.0
        if UNITS.search(text):
            stats["units removed"] += 1
            text = UNITS.sub("", text)
        if re.fullmatch(r"-?\d+,\d+", text):
            stats["comma decimals fixed"] += 1
            text = text.replace(",", ".")
        # Anything unrecognised raises an error rather than being silently lost
        number = float(text)

    if number in SENTINELS:
        stats["-999 codes -> NaN"] += 1
        return np.nan
    return number


def parse_outcome(value):
    key = normalise(value)
    if key.endswith(".0"):
        key = key[:-2]
    if key in MISSING_TOKENS:
        return np.nan
    if key not in OUTCOMES:
        raise ValueError(f"Unknown outcome label: {value!r}")
    return OUTCOMES[key]


def clean(df):
    stats = {k: 0 for k in [
        "quotes removed", "units removed", "comma decimals fixed",
        "word 'zero' -> 0", "missing words/blanks -> NaN", "-999 codes -> NaN"]}
    out = pd.DataFrame(index=df.index)

    for col in FEATURES:
        out[col] = [parse_number(v, stats) for v in df[col]]
    out["Outcome"] = pd.array([parse_outcome(v) for v in df["Outcome"]], dtype="Int64")
    stats["outcome labels rewritten as 0/1"] = sum(
        str(v).strip() not in {"0", "1"} for v in df["Outcome"])

    zeros = out[ZERO_IMPOSSIBLE].eq(0)
    out[ZERO_IMPOSSIBLE] = out[ZERO_IMPOSSIBLE].mask(zeros)

    bad_age = out["Age"].notna() & ~out["Age"].between(*AGE_RANGE)
    bad_age_values = out.loc[bad_age, "Age"].tolist()
    out.loc[bad_age, "Age"] = np.nan

    # Duplicates are detected AFTER cleaning, so '33,6' and 33.6 match
    duplicates = out.duplicated()
    out = out[~duplicates].reset_index(drop=True)

    # A patient with no label cannot be used for supervised learning
    unlabelled = out["Outcome"].isna()
    out = out[~unlabelled].reset_index(drop=True)

    for col in ["Pregnancies", "Glucose", "BloodPressure",
                "SkinThickness", "Insulin", "Age"]:
        if (out[col].dropna() % 1 == 0).all():
            out[col] = out[col].astype("Int64")

    return out, stats, zeros.sum(), bad_age_values, duplicates.sum(), unlabelled.sum()


def run_cleaning(input_path, output_path):
    raw = load(input_path)
    out, stats, zeros, bad_ages, n_dup, n_unlabelled = clean(raw)
    out.to_csv(output_path, index=False)

    print("=== CLEANING SUMMARY ===")
    print(f"Rows read: {len(raw)}   Rows kept: {len(out)}")
    print(f"Duplicate rows removed: {n_dup}")
    print(f"Rows without an outcome removed: {n_unlabelled}")
    print("\nValues repaired (counted before duplicate removal):")
    for name, n in stats.items():
        print(f"  {name:<34}{n:>5}")
    print("\nImpossible zeros -> NaN:")
    for col, n in zeros.items():
        print(f"  {col:<34}{n:>5}")
    print(f"\nImpossible ages -> NaN: {len(bad_ages)} {[int(a) for a in bad_ages]}")
    print("\nMissing values in the cleaned data:")
    for col, n in out.isna().sum().items():
        print(f"  {col:<20}{n:>5}  ({n / len(out):.1%})")
    print(f"\nOutcome counts: { {int(k): int(v) for k, v in out['Outcome'].value_counts().items()} }")
    print(f"Saved to {output_path}")
    return out


# ======================================================================
# 2. Exploratory analysis
# ======================================================================
NO, YES = "#2a78d6", "#eb6834"          # colour-blind safe pair
LABELS = {0: "No diabetes (0)", 1: "Diabetes (1)"}
AXIS_LABELS = {
    "Pregnancies": "Number of pregnancies",
    "Glucose": "Glucose (mg/dL)",
    "BloodPressure": "Blood pressure (mmHg)",
    "SkinThickness": "Skin thickness (mm)",
    "Insulin": "Insulin (mu U/ml)",
    "BMI": "BMI (kg/m²)",
    "DiabetesPedigree": "Diabetes pedigree function",
    "Age": "Age (years)",
}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "savefig.dpi": 200})


def save(fig, folder, name):
    fig.savefig(folder / name, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {folder / name}")


def class_balance(df, folder):
    counts = df["Outcome"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([LABELS[i] for i in counts.index], counts.values,
                  color=[NO, YES], width=0.6)
    ax.bar_label(bars, [f"{n} ({n / counts.sum():.1%})" for n in counts], padding=3)
    ax.set(title="Class balance", xlabel="Outcome", ylabel="Number of patients")
    ax.margins(y=0.12)
    save(fig, folder, "class_balance.png")


def distributions(df, folder):
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, (col, label) in zip(axes.flat, AXIS_LABELS.items()):
        values = df[col].dropna()
        if col == "Pregnancies":
            bins = np.arange(values.min() - 0.5, values.max() + 1.5)
        else:
            bins = np.linspace(values.min(), values.max(), 26)
        for outcome, colour in ((0, NO), (1, YES)):
            group = df.loc[df["Outcome"] == outcome, col].dropna().astype(float)
            # density=True compares shapes despite the unequal class sizes
            ax.hist(group, bins=bins, density=True, color=colour, alpha=0.2,
                    histtype="stepfilled")
            ax.hist(group, bins=bins, density=True, color=colour, linewidth=1.5,
                    histtype="step", label=f"{LABELS[outcome]}")
            ax.axvline(group.median(), color=colour, linestyle="--", linewidth=1.2)
        ax.set(title=f"{col} by outcome (n={len(values)})",
               xlabel=label, ylabel="Density")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center",
               ncol=2, frameon=False)
    fig.suptitle("Feature distributions split by outcome (dashed line = median)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    save(fig, folder, "feature_distributions.png")


def correlation_heatmap(df, folder):
    corr = df.astype(float).corr()      # Pearson, pairwise-complete rows
    cmap = LinearSegmentedColormap.from_list("bwr_soft", [NO, "#f0efec", "#d03b3b"])
    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            r = corr.iat[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(r) > 0.65 else "black")
    fig.colorbar(image, ax=ax, label="Pearson correlation (r)")
    ax.set(title="Correlation between features and outcome",
           xlabel="Variable", ylabel="Variable")
    save(fig, folder, "correlation_heatmap.png")
    return corr


def missing_values(df, folder):
    missing = df.drop(columns="Outcome").isna().sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(missing.index, missing.values, color=NO, height=0.65)
    ax.bar_label(bars, [f"{n} ({n / len(df):.1%})" for n in missing], padding=3)
    ax.set(title=f"Missing values per feature (n={len(df)} patients)",
           xlabel="Number of missing values", ylabel="Feature")
    ax.margins(x=0.18)
    save(fig, folder, "missing_values.png")


def run_eda(df, folder):
    class_balance(df, folder)
    distributions(df, folder)
    corr = correlation_heatmap(df, folder)
    missing_values(df, folder)
    print("\nCorrelation with Outcome:")
    print(corr["Outcome"].drop("Outcome").sort_values(ascending=False).round(3).to_string())


# ======================================================================
# 3. Training and tuning
# ======================================================================
SPLITS = {"80/20": 0.20, "70/30": 0.30, "60/40": 0.40}
SEEDS = range(10)
FINAL_SEED = 42
F2 = make_scorer(fbeta_score, beta=2)


def make_pipeline(model):
    # The imputer is fitted only on the data passed to fit(), so neither the
    # test set nor a validation fold can leak into the medians.
    impute = SimpleImputer(strategy="median", add_indicator=True)
    return Pipeline([("impute", impute), ("model", model)])


def models(y_train, seed):
    ratio = (y_train == 0).sum() / (y_train == 1).sum()   # training data only
    return {
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=seed, n_jobs=1)),
        "XGBoost": make_pipeline(XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=ratio,
            eval_metric="logloss", random_state=seed, n_jobs=1)),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    result = {"F2": fbeta_score(y, pred, beta=2),
              "Accuracy": accuracy_score(y, pred),
              "Recall": recall_score(y, pred),
              "Precision": precision_score(y, pred, zero_division=0),
              "ROC_AUC": roc_auc_score(y, proba),
              "PR_AUC": average_precision_score(y, proba)}
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    result.update(Specificity=tn / (tn + fp), TP=tp, FN=fn, FP=fp, TN=tn)
    return result


def compare_splits(X, y, folder):
    rows = []
    for split, test_size in SPLITS.items():
        for seed in SEEDS:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed)
            for name, model in models(y_tr, seed).items():
                model.fit(X_tr, y_tr)
                rows.append({"Split": split, "Model": name, "Seed": seed,
                             **evaluate(model, X_te, y_te)})
    runs = pd.DataFrame(rows)
    runs.to_csv(folder / "split_comparison_runs.csv", index=False)
    table = runs.groupby(["Model", "Split"], sort=False)[
        ["F2", "Recall", "Precision", "ROC_AUC"]].agg(["mean", "std"])
    print("\n=== SPLIT COMPARISON (untuned, 10 seeds each) ===")
    print(table.round(3).to_string())


SEARCH_SPACES = {
    "Random Forest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [3, 4, 6, 8, None],
        "model__min_samples_leaf": [1, 3, 5, 10, 20],
        "model__max_features": ["sqrt", 0.5, 0.8],
        "model__class_weight": ["balanced", {0: 1, 1: 3}, {0: 1, 1: 4}],
    },
    "XGBoost": {
        "model__n_estimators": [50, 100, 200, 400],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.01, 0.03, 0.1],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [1, 5, 10],
        "model__scale_pos_weight": [1.87, 3, 4],
    },
}


def bootstrap_ci(y, pred, metric, n=2000):
    rng = np.random.default_rng(0)
    y, pred = np.asarray(y), np.asarray(pred)
    scores = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        scores.append(metric(y[i], pred[i]))
    return np.percentile(scores, [2.5, 97.5])


def tune(X, y, folder):
    # The split is fixed in advance (not picked from the test scores above)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=FINAL_SEED)
    search_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3,
                                        random_state=FINAL_SEED)
    final, fitted = [], {}
    baseline = DummyClassifier(strategy="constant", constant=1).fit(X_tr, y_tr)
    final.append({"Model": "Flag everyone (baseline)",
                  **evaluate(baseline, X_te, y_te)})

    for name, pipe in models(y_tr, FINAL_SEED).items():
        search = RandomizedSearchCV(
            pipe, SEARCH_SPACES[name], n_iter=40, scoring=F2, cv=search_cv,
            random_state=FINAL_SEED, n_jobs=-1)
        search.fit(X_tr, y_tr)

        # Choose the decision threshold by cross-validation on training data too
        thresholded = TunedThresholdClassifierCV(
            search.best_estimator_, scoring=F2, thresholds=200,
            cv=StratifiedKFold(5, shuffle=True, random_state=FINAL_SEED),
            n_jobs=-1)
        thresholded.fit(X_tr, y_tr)

        print(f"\n=== {name} ===")
        print(f"Best CV F2 (threshold 0.5): {search.best_score_:.3f}")
        print(f"Best parameters: {search.best_params_}")
        print(f"Chosen threshold: {thresholded.best_threshold_:.3f} "
              f"(CV F2 {thresholded.best_score_:.3f})")

        fitted[name] = {"default": search.best_estimator_,
                        "thresholded": thresholded}

        for label, model in ((f"{name}, tuned, threshold 0.5", search.best_estimator_),
                             (f"{name}, tuned threshold", thresholded)):
            final.append({"Model": label, **evaluate(model, X_te, y_te)})
            pred = model.predict(X_te)
            lo, hi = bootstrap_ci(y_te, pred, recall_score)
            f_lo, f_hi = bootstrap_ci(
                y_te, pred, lambda a, b: fbeta_score(a, b, beta=2))
            print(f"{label}: 95% CI recall {lo:.2f}-{hi:.2f}, "
                  f"F2 {f_lo:.2f}-{f_hi:.2f}")

    final = pd.DataFrame(final)
    final.to_csv(folder / "final_test_results.csv", index=False)
    print(f"\n=== TEST SET RESULTS (n={len(y_te)}, diabetic={int(y_te.sum())}) ===")
    print(final.round(3).to_string(index=False))
    return fitted, final, (X_tr, X_te, y_tr, y_te)


# ======================================================================
# 4. Evaluation of the tuned models
# ======================================================================
def metrics_table(final, folder):
    cols = ["F2", "Recall", "Precision", "Specificity", "Accuracy",
            "ROC_AUC", "PR_AUC"]
    cells = [[f"{v:.3f}" for v in row] for row in final[cols].to_numpy()]
    fig, ax = plt.subplots(figsize=(13, 2.4))
    ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=list(final["Model"]),
                     colLabels=cols, cellLoc="center", loc="center")
    table.scale(1, 1.6)
    ax.set_title("Test-set metrics")
    save(fig, folder, "metrics_table.png")


def confusion_matrices(fitted, X_te, y_te, folder):
    cmap = LinearSegmentedColormap.from_list("blues", ["#f0efec", NO])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), layout="constrained")
    items = [(name, kind, model) for name, group in fitted.items()
             for kind, model in group.items()]
    for ax, (name, kind, model) in zip(axes.flat, items):
        cm = confusion_matrix(y_te, model.predict(X_te))
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=(y_te == 0).sum())
        share = cm / cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%} of actual)",
                        ha="center", va="center",
                        color="white" if cm[i, j] > 55 else "black")
        threshold = 0.5 if kind == "default" else model.best_threshold_
        ax.set(title=f"{name}, threshold {threshold:.3f}",
               xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["No diabetes", "Diabetes"],
               yticklabels=["No diabetes", "Diabetes"])
    fig.suptitle("Test-set confusion matrices (tuned models)")
    save(fig, folder, "confusion_matrices.png")


def roc_curves(fitted, X_te, y_te, folder):
    fig, ax = plt.subplots(figsize=(7, 6))
    for (name, group), colour in zip(fitted.items(), (NO, YES)):
        proba = group["default"].predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, proba)
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{name} (AUC {roc_auc_score(y_te, proba):.3f})")
        for kind, marker in (("default", "o"), ("thresholded", "s")):
            tn, fp, fn, tp = confusion_matrix(
                y_te, group[kind].predict(X_te)).ravel()
            ax.plot(fp / (fp + tn), tp / (tp + fn), marker, color=colour,
                    markersize=8, markeredgecolor="white")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance (AUC 0.500)")
    ax.plot([], [], "o", color="grey", label="Threshold 0.5")
    ax.plot([], [], "s", color="grey", label="Tuned threshold")
    ax.set(title="Test-set ROC curves", xlabel="False positive rate",
           ylabel="True positive rate (recall)")
    ax.legend(loc="lower right", frameon=False)
    save(fig, folder, "roc_curves.png")


def xgboost_curves(pipeline, X_tr, X_te, y_tr, y_te, folder):
    """Diagnostic refit only. The test curve is NOT used to choose anything."""
    imputer = pipeline.named_steps["impute"]          # fitted on training data
    train, test = imputer.transform(X_tr), imputer.transform(X_te)
    model = clone(pipeline.named_steps["model"]).set_params(
        n_estimators=500, eval_metric=["logloss", "auc"])
    model.fit(train, y_tr, eval_set=[(train, y_tr), (test, y_te)], verbose=False)
    history = model.evals_result()
    chosen = pipeline.named_steps["model"].n_estimators

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, label in zip(axes, ("logloss", "auc"), ("Log loss", "ROC AUC")):
        for key, name, colour in (("validation_0", "Train", NO),
                                  ("validation_1", "Test", YES)):
            values = history[key][metric]
            ax.plot(range(1, len(values) + 1), values, color=colour,
                    linewidth=2, label=name)
        ax.axvline(chosen, color="grey", linestyle="--",
                   label=f"Tuned model ({chosen} rounds)")
        ax.set(title=f"XGBoost {label} per boosting round",
               xlabel="Boosting round", ylabel=label)
        ax.legend(frameon=False)
    save(fig, folder, "xgboost_curves.png")
    for key, name in (("validation_0", "train"), ("validation_1", "test")):
        h = history[key]
        print(f"XGBoost {name} at round {chosen}: logloss "
              f"{h['logloss'][chosen - 1]:.3f}, AUC {h['auc'][chosen - 1]:.3f}; "
              f"at round 500: logloss {h['logloss'][-1]:.3f}, AUC {h['auc'][-1]:.3f}")


def forest_oob(pipeline, X_tr, y_tr, folder):
    train = pipeline.named_steps["impute"].transform(X_tr)
    forest = clone(pipeline.named_steps["model"]).set_params(
        warm_start=True, oob_score=True)
    sizes = list(range(50, 601, 25))
    errors = []
    for n in sizes:                       # warm_start adds trees to the forest
        forest.set_params(n_estimators=n).fit(train, y_tr)
        errors.append(1 - forest.oob_score_)
    chosen = pipeline.named_steps["model"].n_estimators

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sizes, errors, color=NO, linewidth=2)
    ax.axvline(chosen, color="grey", linestyle="--",
               label=f"Tuned model ({chosen} trees)")
    ax.set(title="Random Forest out-of-bag error against number of trees",
           xlabel="Number of trees", ylabel="OOB error (1 - accuracy)")
    ax.legend(frameon=False)
    save(fig, folder, "random_forest_oob.png")
    print(f"OOB error at {chosen} trees: {errors[sizes.index(chosen)]:.3f}; "
          f"range {min(errors):.3f}-{max(errors):.3f}")


def feature_importances(fitted, X_te, y_te, folder):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for column, ((name, group), colour) in enumerate(zip(fitted.items(), (NO, YES))):
        pipeline = group["default"]
        names = pipeline.named_steps["impute"].get_feature_names_out()
        builtin = pd.Series(pipeline.named_steps["model"].feature_importances_,
                            index=[n.replace("missingindicator_", "missing: ")
                                   for n in names]).sort_values()
        axes[0, column].barh(builtin.index, builtin.values, color=colour)
        kind = "impurity" if name == "Random Forest" else "gain"
        axes[0, column].set(title=f"{name}: built-in ({kind}, training data)",
                            xlabel="Share of total importance", ylabel="Feature")

        result = permutation_importance(
            pipeline, X_te, y_te, scoring="roc_auc", n_repeats=30,
            random_state=FINAL_SEED)
        order = result.importances_mean.argsort()
        axes[1, column].barh(X_te.columns[order], result.importances_mean[order],
                             xerr=result.importances_std[order], color=colour)
        axes[1, column].set(title=f"{name}: permutation (test data)",
                            xlabel="Drop in ROC AUC when shuffled",
                            ylabel="Feature")
        print(f"\n{name} permutation importance:")
        print(pd.Series(result.importances_mean, index=X_te.columns)
              .sort_values(ascending=False).round(3).to_string())
    fig.tight_layout()
    save(fig, folder, "feature_importances.png")


# ======================================================================
# Run everything
# ======================================================================
def main(input_path="MLNN_assignment_data_2026A.xlsx", out_dir="results"):
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)

    # 1. Cleaning
    df = run_cleaning(input_path, folder / "diabetes_clean.csv")
    # 2. Exploratory analysis
    run_eda(df, folder)
    # 3. Split comparison, then tuning
    X = df.drop(columns="Outcome").astype(float)
    y = df["Outcome"].astype(int)
    compare_splits(X, y, folder)
    fitted, final, (X_tr, X_te, y_tr, y_te) = tune(X, y, folder)
    # 4. Evaluation of the tuned models
    metrics_table(final, folder)
    confusion_matrices(fitted, X_te, y_te, folder)
    roc_curves(fitted, X_te, y_te, folder)
    xgboost_curves(fitted["XGBoost"]["default"], X_tr, X_te, y_tr, y_te, folder)
    forest_oob(fitted["Random Forest"]["default"], X_tr, y_tr, folder)
    feature_importances(fitted, X_te, y_te, folder)


if __name__ == "__main__":
    main(*sys.argv[1:3])