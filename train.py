"""Train, compare, calibrate and save the symptom-likelihood model.

Usage:
    python train.py                       # uses synthetic data
    python train.py --csv my_data.csv     # CSV with the symptom columns + 'condition'
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss,
                             top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import BernoulliNB

from symptom_data import SYMPTOMS, generate_dataset

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="optional real dataset (symptom columns + 'condition')")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.csv) if args.csv else generate_dataset(seed=SEED)
    X, y = df[SYMPTOMS].to_numpy(), df["condition"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    candidates = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000),
        "naive_bayes": BernoulliNB(),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    }

    # Model selection by cross-validated log loss: for a probability-output
    # tool, well-calibrated probabilities matter more than raw accuracy.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, est in candidates.items():
        ll = -cross_val_score(est, X_train, y_train, cv=cv, scoring="neg_log_loss").mean()
        acc = cross_val_score(est, X_train, y_train, cv=cv, scoring="accuracy").mean()
        cv_scores[name] = {"cv_log_loss": round(ll, 4), "cv_accuracy": round(acc, 4)}
        print(f"{name:20s} CV log-loss={ll:.4f}  accuracy={acc:.4f}")

    best_name = min(cv_scores, key=lambda n: cv_scores[n]["cv_log_loss"])
    print(f"\nSelected: {best_name}")

    # Calibration only helps models whose probabilities are skewed (e.g. random
    # forests). Logistic regression is usually already calibrated, and wrapping
    # it can make things worse, so decide using cross-validation.
    calibrated = CalibratedClassifierCV(candidates[best_name], method="sigmoid", cv=5)
    cal_ll = -cross_val_score(calibrated, X_train, y_train, cv=cv, scoring="neg_log_loss").mean()
    use_calibration = cal_ll < cv_scores[best_name]["cv_log_loss"]
    print(f"Calibrated CV log-loss={cal_ll:.4f} -> "
          f"{'using' if use_calibration else 'skipping'} calibration")
    model = calibrated if use_calibration else candidates[best_name]
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)
    pred = model.classes_[proba.argmax(axis=1)]
    metrics = {
        "selected_model": best_name,
        "calibrated": bool(use_calibration),
        "candidates": cv_scores,
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_top2_accuracy": round(
            top_k_accuracy_score(y_test, proba, k=2, labels=model.classes_), 4),
        "test_macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "test_log_loss": round(log_loss(y_test, proba, labels=model.classes_), 4),
        "note": "Evaluated on synthetic data unless --csv was supplied; "
                "scores reflect the data generator, not clinical accuracy.",
    }
    print("\n" + classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y_test, pred, labels=model.classes_),
                       index=model.classes_, columns=model.classes_))
    print(json.dumps(metrics, indent=2))

    joblib.dump({"model": model, "symptoms": SYMPTOMS,
                 "classes": list(model.classes_)}, args.out)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved {args.out} and metrics.json")


if __name__ == "__main__":
    main()
