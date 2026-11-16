"""Evaluate fixed configurations without further model or threshold selection."""

import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.data import FEATURES, ROOT, SOURCE_SHA256, clean_data, load_data, make_split
from src.models import make_models
from src.preprocessing import make_preprocessor

FROZEN_SHA256 = "62de0c01353580233873b8e3f025eda4da4a1536f85e92ec89167797523c228f"


def read_frozen():
    text = (ROOT / "outputs/frozen_configuration.json").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != FROZEN_SHA256:
        raise ValueError("The Phase 4 frozen configuration changed.")
    frozen = json.loads(text)
    baseline_text = (ROOT / "outputs/baseline_settings.json").read_text(encoding="utf-8")
    if hashlib.sha256(baseline_text.encode()).hexdigest() != frozen["baseline_settings_sha256"]:
        raise ValueError("Baseline settings differ from the frozen record.")
    if frozen["sklearn_version"] != sklearn.__version__ or frozen["features"] != FEATURES:
        raise ValueError("Feature list or scikit-learn version differs from Phase 4.")
    if frozen["source_sha256"] != SOURCE_SHA256:
        raise ValueError("Source differs from Phase 4.")
    return frozen, json.loads(baseline_text)


def fixed_models(frozen, baselines):
    models = {}
    for stage, settings in [("Baseline", baselines), ("Tuned", frozen["configurations"])]:
        for name, config in settings.items():
            pipeline = make_models()[name]
            pipeline.set_params(preprocessing=make_preprocessor(config["scale_numeric"]))
            pipeline["classifier"].set_params(**config["classifier"])
            models[f"{stage}: {name}"] = pipeline
    return models


def prediction_metrics(truth, prediction, probability):
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(truth, prediction),
            "precision": precision_score(truth, prediction, zero_division=0),
            "recall": recall_score(truth, prediction, zero_division=0),
            "f1": f1_score(truth, prediction, zero_division=0),
            "roc_auc": roc_auc_score(truth, probability),
            "average_precision": average_precision_score(truth, probability),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def subgroup_errors(test, prediction):
    rows = []
    for feature in ["gender", "SeniorCitizen"]:
        for group in sorted(test[feature].unique()):
            mask = test[feature].eq(group).to_numpy()
            truth = test.loc[mask, "Churn"]
            tn, fp, fn, tp = confusion_matrix(truth, np.asarray(prediction)[mask], labels=[0, 1]).ravel()
            rows.append({"feature": feature, "group": group, "customers": int(mask.sum()),
                         "actual_churners": int(tp + fn), "actual_stayers": int(tn + fp),
                         "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                         "recall": tp / (tp + fn) if tp + fn else np.nan,
                         "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan})
    return pd.DataFrame(rows)


def synthetic_customer():
    """Invented demonstration input, not a customer copied from the dataset."""
    return {"tenure": 5, "MonthlyCharges": 85.0, "TotalCharges": 425.0,
            "gender": "Male", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}


def run_evaluation():
    frozen, baselines = read_frozen()
    train, test = make_split(clean_data(load_data()))
    for name, partition in [("train", train), ("test", test)]:
        manifest = partition[["customerID"]].copy()
        manifest.insert(0, "original_row_index", partition.index)
        digest = hashlib.sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        if digest != frozen["split"]["manifest_sha256"][name]:
            raise ValueError("Split membership or row order changed.")
    X_train, y_train = train[FEATURES], train.Churn
    X_test, y_test = test[FEATURES], test.Churn
    predictions = pd.DataFrame({"original_row_index": test.index, "truth": y_test.to_numpy()})
    rows, selected = [], None
    selected_label = f"Tuned: {frozen['selected_model']}"
    for label, pipeline in fixed_models(frozen, baselines).items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        positive = list(pipeline.classes_).index(1)
        probability = pipeline.predict_proba(X_test)[:, positive]
        predictions[f"{label} prediction"] = prediction
        predictions[f"{label} probability"] = probability
        rows.append({"configuration": label, **prediction_metrics(y_test, prediction, probability)})
        if label == selected_label:
            selected = pipeline
    results = pd.DataFrame(rows)
    groups = subgroup_errors(test, predictions[f"{selected_label} prediction"])
    example = synthetic_customer()
    example_frame = pd.DataFrame([example])[FEATURES]
    demo = {"kind": "synthetic example; no observed outcome", "model": selected_label,
            "inputs": example, "predicted_class": int(selected.predict(example_frame)[0]),
            "churn_score": float(selected.predict_proba(example_frame)[0, list(selected.classes_).index(1)])}
    tables = ROOT / "outputs/tables"
    results.to_csv(tables / "final_results.csv", index=False, lineterminator="\n")
    groups.to_csv(tables / "selected_subgroup_errors.csv", index=False, lineterminator="\n")
    # Customer-level evidence stays local under the existing ignored data folder.
    local = ROOT / "data/processed/final_predictions.csv"
    local.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(local, index=False, lineterminator="\n")
    (ROOT / "outputs/prediction_example.json").write_text(json.dumps(demo, indent=2) + "\n", encoding="utf-8")
    record = {"test_evaluated": True, "frozen_configuration_sha256": FROZEN_SHA256,
              "selected_configuration": selected_label, "training_rows": len(train), "test_rows": len(test),
              "prediction_rule": "classifier.predict; unchanged", "configurations_evaluated": len(results),
              "post_test_tuning": False, "final_results_sha256": hashlib.sha256(
                  (tables / "final_results.csv").read_bytes()).hexdigest()}
    (ROOT / "outputs/evaluation_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return results, groups, predictions, selected, demo
