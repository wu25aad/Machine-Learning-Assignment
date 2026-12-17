
# ============================================================
# DIABETES PREDICTION: RANDOM FOREST VS XGBOOST
# Complete Training, Tuning, Evaluation and Visualisation
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "diabetes_cleaned_for_eda.xlsx"

OUTPUT_DIR = "diabetes_model_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

CV_FOLDS = 5
SEARCH_ITERATIONS = 20

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

TARGET = "Outcome"

# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

df = pd.read_excel(DATA_PATH)

X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

# Unknown outcomes cannot be used for supervised learning
valid_target = df[TARGET].notna()

X = X.loc[valid_target]
y = df.loc[valid_target, TARGET].astype(int)

print("\nDATASET INFORMATION")
print("-" * 55)
print("Total usable records:", len(X))
print("Features:", len(FEATURES))
print("\nClass distribution:")
print(y.value_counts())

# Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ============================================================
# 3. CROSS-VALIDATION CONFIGURATION
# ============================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Recall is the primary optimisation metric
SCORING = "recall"

# ============================================================
# 4. RANDOM FOREST PIPELINE AND HYPERPARAMETER TUNING
# ============================================================

rf_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),
    (
        "model",
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
            oob_score=True
        )
    )
])

rf_parameters = {
    "model__n_estimators": [100, 200, 300, 500, 700],
    "model__max_depth": [None, 4, 6, 8, 10, 15],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6],
    "model__max_features": ["sqrt", 0.8],
    "model__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

print("\nTUNING RANDOM FOREST")
print("-" * 55)

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameters,
    n_iter=SEARCH_ITERATIONS,
    scoring=SCORING,
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    refit=True,
    verbose=1
)

rf_search.fit(X_train, y_train)

best_rf = rf_search.best_estimator_

print("\nBest Random Forest CV Recall:",
      round(rf_search.best_score_, 4))

print("\nBest Random Forest Parameters:")
print(rf_search.best_params_)

# ============================================================
# 5. XGBOOST PIPELINE AND HYPERPARAMETER TUNING
# ============================================================

xgb_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),
    (
        "model",
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist"
        )
    )
])

xgb_parameters = {
    "model__n_estimators": [100, 150, 200, 300, 400],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 7],
    "model__reg_lambda": [1, 2, 5, 10],
    "model__gamma": [0, 0.1, 0.3, 0.5]
}

print("\nTUNING XGBOOST")
print("-" * 55)

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_parameters,
    n_iter=SEARCH_ITERATIONS,
    scoring=SCORING,
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    refit=True,
    verbose=1
)

xgb_search.fit(X_train, y_train)

best_xgb_pipeline = xgb_search.best_estimator_

print("\nBest XGBoost CV Recall:",
      round(xgb_search.best_score_, 4))

print("\nBest XGBoost Parameters:")
print(xgb_search.best_params_)

# ============================================================
# 6. TEST SET PREDICTIONS
# ============================================================

rf_predictions = best_rf.predict(X_test)
rf_probabilities = best_rf.predict_proba(X_test)[:, 1]

xgb_predictions = best_xgb_pipeline.predict(X_test)
xgb_probabilities = best_xgb_pipeline.predict_proba(X_test)[:, 1]

# ============================================================
# 7. PERFORMANCE METRICS TABLE
# ============================================================

def calculate_metrics(name, actual, predicted, probabilities):

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),

        "Recall / Sensitivity": recall_score(
            actual, predicted, zero_division=0
        ),

        "Specificity": (
            confusion_matrix(actual, predicted, labels=[0, 1])[0, 0]
            /
            max(
                confusion_matrix(actual, predicted, labels=[0, 1])[0].sum(),
                1
            )
        ),

        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            actual, probabilities
        ),

        "PR-AUC": average_precision_score(
            actual, probabilities
        )
    }


metrics_df = pd.DataFrame([
    calculate_metrics(
        "Random Forest",
        y_test,
        rf_predictions,
        rf_probabilities
    ),

    calculate_metrics(
        "XGBoost",
        y_test,
        xgb_predictions,
        xgb_probabilities
    )
])

print("\nTEST SET PERFORMANCE COMPARISON")
print("=" * 90)
print(metrics_df.round(4).to_string(index=False))

metrics_df.to_csv(
    f"{OUTPUT_DIR}/test_metrics.csv",
    index=False
)

# ============================================================
# 8. CONFUSION MATRICES
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = [
    ("Random Forest", rf_predictions),
    ("XGBoost", xgb_predictions)
]

for ax, (name, predictions) in zip(axes, models):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax
    )

    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 9. ROC CURVE COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))

RocCurveDisplay.from_predictions(
    y_test,
    rf_probabilities,
    name="Random Forest",
    ax=ax
)

RocCurveDisplay.from_predictions(
    y_test,
    xgb_probabilities,
    name="XGBoost",
    ax=ax
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_title("ROC Curve Comparison")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/roc_curve_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 10. XGBOOST TRAINING AND TESTING LOSS / AUC
# ============================================================

# Transform data using the imputer fitted ONLY on training data
xgb_imputer = best_xgb_pipeline.named_steps["imputer"]

X_train_imputed = xgb_imputer.transform(X_train)
X_test_imputed = xgb_imputer.transform(X_test)

# Extract tuned XGBoost parameters
best_xgb_parameters = {
    key.replace("model__", ""): value
    for key, value in xgb_search.best_params_.items()
}

# Build a fresh model with the tuned hyperparameters
xgb_final = XGBClassifier(
    **best_xgb_parameters,
    objective="binary:logistic",
    eval_metric=["logloss", "auc"],
    random_state=RANDOM_STATE,
    n_jobs=1,
    tree_method="hist"
)

# Monitor train and test performance at every boosting round.
# Test data is not used for fitting, tuning or early stopping.
xgb_final.fit(
    X_train_imputed,
    y_train,
    eval_set=[
        (X_train_imputed, y_train),
        (X_test_imputed, y_test)
    ],
    verbose=False
)

history = xgb_final.evals_result()

train_history = history["validation_0"]
test_history = history["validation_1"]

rounds = np.arange(
    1,
    len(train_history["logloss"]) + 1
)

# Plot training and testing loss
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    rounds,
    train_history["logloss"],
    label="Training Loss"
)

ax.plot(
    rounds,
    test_history["logloss"],
    label="Testing Loss"
)

ax.set_title("XGBoost Log Loss per Boosting Round")
ax.set_xlabel("Boosting Round")
ax.set_ylabel("Log Loss")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/xgboost_loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Plot training and testing AUC
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    rounds,
    train_history["auc"],
    label="Training AUC"
)

ax.plot(
    rounds,
    test_history["auc"],
    label="Testing AUC"
)

ax.set_title("XGBoost AUC per Boosting Round")
ax.set_xlabel("Boosting Round")
ax.set_ylabel("ROC-AUC")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/xgboost_auc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save boosting history
boosting_history = pd.DataFrame({
    "Round": rounds,
    "Training Log Loss": train_history["logloss"],
    "Testing Log Loss": test_history["logloss"],
    "Training AUC": train_history["auc"],
    "Testing AUC": test_history["auc"]
})

boosting_history.to_csv(
    f"{OUTPUT_DIR}/xgboost_boosting_history.csv",
    index=False
)

# ============================================================
# 11. RANDOM FOREST OUT-OF-BAG ERROR VS NUMBER OF TREES
# ============================================================

# Fit imputer on training data only
rf_imputer = best_rf.named_steps["imputer"]

X_train_rf = rf_imputer.transform(X_train)

# Obtain tuned RF parameters
best_rf_parameters = {
    key.replace("model__", ""): value
    for key, value in rf_search.best_params_.items()
}

# Use warm_start to add trees progressively
rf_oob = RandomForestClassifier(
    **best_rf_parameters,
    bootstrap=True,
    oob_score=True,
    warm_start=True,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

tree_counts = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700]

oob_errors = []

for number_of_trees in tree_counts:

    rf_oob.set_params(
        n_estimators=number_of_trees
    )

    rf_oob.fit(
        X_train_rf,
        y_train
    )

    oob_error = 1 - rf_oob.oob_score_

    oob_errors.append(oob_error)

    print(
        f"RF Trees: {number_of_trees} | "
        f"OOB Error: {oob_error:.4f}"
    )

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    tree_counts,
    oob_errors,
    marker="o"
)

ax.set_title("Random Forest Out-of-Bag Error vs Number of Trees")
ax.set_xlabel("Number of Trees")
ax.set_ylabel("Out-of-Bag Classification Error")
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/random_forest_oob_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

oob_df = pd.DataFrame({
    "Number of Trees": tree_counts,
    "OOB Error": oob_errors
})

oob_df.to_csv(
    f"{OUTPUT_DIR}/random_forest_oob_results.csv",
    index=False
)

# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

# Feature names after median imputation and missing indicators
feature_names = (
    xgb_imputer.get_feature_names_out()
)

rf_importance = (
    best_rf.named_steps["model"].feature_importances_
)

xgb_importance = (
    xgb_final.feature_importances_
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Random Forest": rf_importance,
    "XGBoost": xgb_importance
})

importance_df.to_csv(
    f"{OUTPUT_DIR}/feature_importances.csv",
    index=False
)

# Plot Random Forest importance
rf_sorted = importance_df.sort_values(
    "Random Forest",
    ascending=True
)

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    rf_sorted["Feature"],
    rf_sorted["Random Forest"]
)

ax.set_title("Random Forest Feature Importance")
ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)")
ax.set_ylabel("Features")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Plot XGBoost importance
xgb_sorted = importance_df.sort_values(
    "XGBoost",
    ascending=True
)

fig, ax = plt.subplots(figsize=(9, 6))

ax.barh(
    xgb_sorted["Feature"],
    xgb_sorted["XGBoost"]
)

ax.set_title("XGBoost Feature Importance")
ax.set_xlabel("Feature Importance")
ax.set_ylabel("Features")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/xgboost_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 13. CLASSIFICATION REPORTS
# ============================================================

print("\nRANDOM FOREST CLASSIFICATION REPORT")
print("=" * 55)

print(
    classification_report(
        y_test,
        rf_predictions,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
    )
)

print("\nXGBOOST CLASSIFICATION REPORT")
print("=" * 55)

print(
    classification_report(
        y_test,
        xgb_predictions,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
    )
)

# ============================================================
# 14. BEST MODEL BASED ON TEST RECALL
# ============================================================

best_model_name = metrics_df.loc[
    metrics_df["Recall / Sensitivity"].idxmax(),
    "Model"
]

print("\nBEST MODEL BY TEST RECALL")
print("=" * 55)
print(best_model_name)

# ============================================================
# 15. SAVE FINAL MODELS AND REPORT
# ============================================================

import joblib

joblib.dump(
    best_rf,
    f"{OUTPUT_DIR}/random_forest_pipeline.pkl"
)

joblib.dump(
    best_xgb_pipeline,
    f"{OUTPUT_DIR}/xgboost_pipeline.pkl"
)

# Save final comparison report
with open(
    f"{OUTPUT_DIR}/model_summary.txt",
    "w"
) as file:

    file.write("DIABETES CLASSIFICATION MODEL REPORT\n")
    file.write("=" * 55 + "\n\n")

    file.write("Random Forest Best CV Recall: ")
    file.write(str(rf_search.best_score_) + "\n")

    file.write("XGBoost Best CV Recall: ")
    file.write(str(xgb_search.best_score_) + "\n\n")

    file.write("TEST METRICS\n")
    file.write(metrics_df.to_string(index=False))

    file.write("\n\nBEST MODEL BY TEST RECALL: ")
    file.write(best_model_name)

print("\n" + "=" * 65)
print("ALL MODEL TRAINING AND EVALUATION TASKS COMPLETED")
print("=" * 65)

print("\nOutput directory:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)
