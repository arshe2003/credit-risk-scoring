"""Credit risk scoring on the German Credit dataset.

Predicts whether a loan applicant will default (Risk = "bad"), using
logistic regression and a random forest for comparison. Run from this
folder:

    python3 credit_risk_scoring.py

Outputs: charts/roc_curve.png, charts/drivers.png,
charts/confusion_matrix.png and scores.csv (the test set with predicted
default probabilities).
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "german_credit_data.csv"
CHARTS_DIR = BASE / "charts"
SCORES_FILE = BASE / "scores.csv"
RANDOM_STATE = 42

NUMERIC_FEATURES = ["Age", "Job", "Credit amount", "Duration"]
CATEGORICAL_FEATURES = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    """Read the data and build the default flag (1 = bad risk, 0 = good)."""
    df = pd.read_csv(DATA_FILE, index_col=0)
    df["default"] = (df["Risk"] == "bad").astype(int)
    # Empty saving/checking account fields mean the applicant has no
    # account of that type on record, so they become their own category.
    df["Saving accounts"] = df["Saving accounts"].fillna("unknown")
    df["Checking account"] = df["Checking account"].fillna("unknown")
    return df


def build_preprocessor():
    """Scale the numeric features; one-hot encode the categorical ones."""
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models():
    """Logistic regression is the main model; the forest is a comparison."""
    logistic = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    forest = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300, random_state=RANDOM_STATE, class_weight="balanced"
                ),
            ),
        ]
    )
    return {"Logistic regression": logistic, "Random forest": forest}


def evaluate(name, model, X_test, y_test):
    """Score one model and print its metrics on the default class."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision (default)": precision_score(y_test, y_pred),
        "recall (default)": recall_score(y_test, y_pred),
        "f1 (default)": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    print(f"\n{name}")
    for label, value in metrics.items():
        print(f"  {label:<20} {value:.3f}")
    print("  confusion matrix (rows = actual, cols = predicted)")
    print(confusion_matrix(y_test, y_pred))
    return y_pred, y_prob, metrics


def plot_roc(results, y_test):
    """ROC curves for both models on one chart."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (_, y_prob) in results.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="No skill (AUC 0.500)")
    ax.set_xlabel("False positive rate (good borrowers flagged)")
    ax.set_ylabel("True positive rate (defaults caught)")
    ax.set_title("ROC curves — German Credit test set (n = 200)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def plot_confusion(results, y_test):
    """Confusion matrix for each model, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (name, (y_pred, _)) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Greens")
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Good", "Default"])
        ax.set_yticklabels(["Good", "Default"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13)
    fig.suptitle("Confusion matrices — test set (n = 200)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def feature_names(model):
    """Feature names after one-hot encoding, without the step prefixes."""
    raw = model.named_steps["prep"].get_feature_names_out()
    return [name.split("__", 1)[1] for name in raw]


def plot_drivers(logistic, forest):
    """What moves the score: logistic coefficients and forest importances."""
    names = feature_names(logistic)
    coef = pd.Series(logistic.named_steps["model"].coef_[0], index=names)
    top_coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(12)
    top_coef = top_coef.sort_values()

    importances = pd.Series(
        forest.named_steps["model"].feature_importances_, index=names
    )
    top_imp = importances.sort_values(ascending=True).tail(12)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    top_coef.plot.barh(ax=axes[0], color="#2e7d32")
    axes[0].set_title("Logistic regression coefficients\n(+ raises default risk)")
    axes[0].set_xlabel("Coefficient")
    top_imp.plot.barh(ax=axes[1], color="#2e7d32")
    axes[1].set_title("Random forest feature importance")
    axes[1].set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "drivers.png", dpi=150)
    plt.close(fig)
    return coef


def save_scores(X_test, y_test, y_pred, y_prob):
    """Test set with actual outcome, prediction and default probability."""
    scores = X_test.copy()
    scores["actual_default"] = y_test.values
    scores["predicted_default"] = y_pred
    scores["default_probability"] = np.round(y_prob, 3)
    scores.to_csv(SCORES_FILE, index=False)
    return scores


def main():
    df = load_data()
    print(f"Rows: {len(df)}")
    print(f"Defaults (bad risk): {df['default'].sum()} ({df['default'].mean():.1%})")
    print(f"Good: {(1 - df['default']).sum()}")

    X = df[ALL_FEATURES]
    y = df["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows, test: {len(X_test)} rows")

    models = build_models()
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred, y_prob, _ = evaluate(name, model, X_test, y_test)
        results[name] = (y_pred, y_prob)

    plot_roc(results, y_test)
    plot_confusion(results, y_test)
    coef = plot_drivers(models["Logistic regression"], models["Random forest"])
    save_scores(
        X_test, y_test, results["Logistic regression"][0], results["Logistic regression"][1]
    )

    print("\nLargest logistic regression coefficients (default risk drivers)")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(12).round(3))
    print(f"\nSaved: {CHARTS_DIR / 'roc_curve.png'}")
    print(f"Saved: {CHARTS_DIR / 'drivers.png'}")
    print(f"Saved: {CHARTS_DIR / 'confusion_matrix.png'}")
    print(f"Saved: {SCORES_FILE} ({len(X_test)} rows)")


if __name__ == "__main__":
    main()
