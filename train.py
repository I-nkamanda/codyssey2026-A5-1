"""Train and compare credit-score and overdue models on synthetic coursework data."""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FEATURES = ["age", "annual_income", "spending_score", "debt_ratio", "credit_card_count", "overdue_count_6m"]
ALPHAS = [0.01, 0.1, 1, 10, 100]


def preprocessing(frame):
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categories = [name for name in frame if name not in numeric]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore"))]), categories),
    ], verbose_feature_names_out=False)


def rule_score(row):
    """Score five hand-authored risk signals, without fitting to outcomes."""
    points = 0
    if row.overdue_count_6m >= 3:
        points += 3
    if row.debt_ratio > 0.70:
        points += 2
    if row.annual_income < 3000:
        points += 2
    if row.credit_card_count > 7:
        points += 1
    if row.debt_ratio > 0.50 and row.overdue_count_6m >= 1:
        points += 2
    return points


def train(frame, output):
    x = frame.loc[:, FEATURES]
    risk = frame.is_overdue
    score = frame.credit_score
    x_train, x_test, risk_train, risk_test, score_train, score_test = train_test_split(
        x, risk, score, test_size=.2, stratify=risk, random_state=SEED,
    )
    def pipe(model):
        return Pipeline([("preprocess", preprocessing(x_train)), ("model", model)])
    reg_cv = KFold(5, shuffle=True, random_state=SEED)
    cls_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    regression = {}
    coefficients = {}
    holdout = pd.DataFrame({"credit_score_actual": score_test, "is_overdue_actual": risk_test})
    for name, constructor in (("Ridge", Ridge), ("Lasso", Lasso)):
        search = GridSearchCV(pipe(constructor()), {"model__alpha": ALPHAS},
                              cv=reg_cv, scoring="neg_mean_squared_error").fit(x_train, score_train)
        raw_prediction = search.predict(x_test)
        prediction = np.clip(raw_prediction, 0, 1000)
        holdout[f"{name.lower()}_credit_score"] = prediction
        regression[name] = {"alpha": search.best_params_["model__alpha"],
                            "rmse": float(np.sqrt(mean_squared_error(score_test, prediction))),
                            "mae": mean_absolute_error(score_test, prediction), "r2": r2_score(score_test, prediction)}
        results = [pipe(constructor(alpha=alpha)).fit(x_train, score_train) for alpha in ALPHAS]
        coefficients[name] = np.array([p.named_steps["model"].coef_ for p in results])
        feature_names = results[0].named_steps["preprocess"].get_feature_names_out()

    logistic = pipe(LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED))
    logistic.fit(x_train, risk_train)
    forest = GridSearchCV(pipe(RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced",
                                                       n_jobs=1)),
                          {"model__max_depth": [5, 9, None], "model__min_samples_leaf": [2, 8]},
                          cv=cls_cv, scoring="f1", n_jobs=1).fit(x_train, risk_train)

    rules = x_test.apply(rule_score, axis=1).to_numpy()
    estimators = {"Logistic Regression": logistic, "Random Forest": forest.best_estimator_}
    predictions = {"Rules": (rules >= 3, rules)}
    holdout["rule_points"] = rules
    for name, pipeline in estimators.items():
        probability = pipeline.predict_proba(x_test)[:, 1]
        predictions[name] = (probability >= .5, probability)
        holdout[f"{name.lower().replace(' ', '_')}_overdue_probability"] = probability

    output.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(output / "holdout_predictions.csv", index_label="synthetic_row")
    classification = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, (labels, values) in predictions.items():
        classification[name] = {
            "accuracy": accuracy_score(risk_test, labels),
            "precision": precision_score(risk_test, labels, zero_division=0),
            "recall": recall_score(risk_test, labels, zero_division=0),
            "f1": f1_score(risk_test, labels),
            "auc": roc_auc_score(risk_test, values),
        }
        RocCurveDisplay.from_predictions(risk_test, values, name=name, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    ConfusionMatrixDisplay.from_predictions(risk_test, predictions["Random Forest"][0], ax=axes[1],
                                            display_labels=["No overdue", "Overdue"], colorbar=False)
    axes[0].set_title("ROC curves on held-out test data")
    axes[1].set_title("Random Forest at threshold 0.50")
    fig.savefig(output / "classification.png", dpi=135)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, (name, matrix) in zip(axes, coefficients.items()):
        for feature, values in zip(feature_names, matrix.T):
            ax.plot(ALPHAS, values, "o-", label=feature)
        ax.set(xscale="log", title=name, xlabel="Alpha", ylabel="Standardized-input coefficient")
    axes[1].legend(fontsize="small")
    fig.savefig(output / "regularization.png", dpi=135)
    plt.close(fig)
    importance = dict(zip(feature_names, forest.best_estimator_.named_steps["model"].feature_importances_))
    order = sorted(importance, key=importance.get)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.barh(order, [importance[name] for name in order])
    ax.set(title="Random Forest feature importance", xlabel="Mean decrease in impurity")
    fig.savefig(output / "feature_importance.png", dpi=135)
    plt.close(fig)

    metrics = {"seed": SEED, "train_rows": len(x_train), "test_rows": len(x_test),
               "test_positive": int(risk_test.sum()), "class_rate": float(risk.mean()),
               "classification": classification, "regression": regression,
               "forest_parameters": forest.best_params_, "feature_importance": importance}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    # Save the fitted preprocessing and model together for the A5-2 follow-up.
    with (output / "overdue_model.pkl").open("wb") as stream:
        pickle.dump(forest.best_estimator_, stream)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("finance_data.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    arguments = parser.parse_args()
    print(json.dumps(train(pd.read_csv(arguments.data), arguments.output), indent=2))
