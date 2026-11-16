# Complete source code


## src/__init__.py

~~~text
"""Helpers for the Telco churn coursework."""
~~~


## src/data.py

~~~text
"""Load the original CSV, clean its types and reproduce the reserved split."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SOURCE_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    """Download once if needed; reject a changed source before reading it."""
    if RAW_PATH.exists():
        contents = RAW_PATH.read_bytes()
    else:
        request = Request(DOWNLOAD_URL, headers={"User-Agent": "ML-coursework"})
        with urlopen(request, timeout=60) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                contents = archive.read(RAW_PATH.name)
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("Dataset hash changed. Review the source before continuing.")
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        RAW_PATH.write_bytes(contents)
    return pd.read_csv(BytesIO(contents), dtype=str, keep_default_na=False)


def clean_data(raw):
    """Keep blank TotalCharges missing; preserve valid service categories."""
    if set(raw.columns) != set(FEATURES + ["customerID", "Churn"]):
        raise ValueError("Unexpected dataset columns.")
    data = raw.copy().apply(lambda column: column.str.strip())
    required = data.drop(columns="TotalCharges")
    if required.isna().any().any() or required.eq("").any().any():
        raise ValueError("Unexpected missing value outside TotalCharges.")
    if data["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs need review before splitting.")
    if not data["Churn"].isin(["No", "Yes"]).all():
        raise ValueError("Churn must contain No or Yes.")
    for column in NUMERIC_FEATURES:
        values = data[column].replace("", np.nan)
        data[column] = pd.to_numeric(values, errors="raise")
        observed = data[column].dropna()
        if not np.isfinite(observed).all() or observed.lt(0).any():
            raise ValueError(f"Invalid numeric values in {column}.")
    if data["tenure"].mod(1).ne(0).any():
        raise ValueError("Tenure must contain whole months.")
    data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    return data


def make_split(data):
    """Use the original 80/20 stratified split, without fitting transforms."""
    return train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["Churn"],
    )
~~~


## src/evaluate.py

~~~text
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
~~~


## src/models.py

~~~text
"""Baseline pipelines and small, explicit hyperparameter grids."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import make_preprocessor


def make_models():
    classifiers = {
        "Majority reference": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform",
                                    algorithm="brute", metric="minkowski", p=2, n_jobs=1),
        "Logistic regression": LogisticRegression(C=1.0, solver="lbfgs",
                                                   max_iter=1000, tol=1e-4,
                                                   class_weight=None, random_state=42),
        "Random forest": RandomForestClassifier(n_estimators=100, criterion="gini",
                                                max_depth=None, min_samples_split=2,
                                                min_samples_leaf=1, max_features="sqrt",
                                                bootstrap=True, class_weight=None,
                                                random_state=42, n_jobs=1),
    }
    return {
        name: Pipeline([("preprocessing", make_preprocessor(name != "Random forest")),
                        ("classifier", classifier)])
        for name, classifier in classifiers.items()
    }


def make_search_grids():
    """Include each original baseline so tuning can retain its settings."""
    return {
        "KNN": {"classifier__n_neighbors": [5, 15, 25],
                "classifier__weights": ["uniform", "distance"]},
        "Logistic regression": {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
        "Random forest": {"classifier__n_estimators": [100, 200],
                          "classifier__max_depth": [None, 8],
                          "classifier__min_samples_leaf": [1, 5]},
    }
~~~


## src/preprocessing.py

~~~text
"""Build unfitted preparation steps for use inside model pipelines."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def make_preprocessor(scale_numeric=True):
    """Impute numeric medians and encode categories using each training fold."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ], remainder="drop")


def make_cv():
    """Share the same five stratified development folds across comparisons."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
~~~


## src/train.py

~~~text
"""Compare baseline pipelines using the same training-only validation folds."""

import json
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, cross_validate

from src.data import FEATURES, ROOT, clean_data, load_data, make_split
from src.models import make_models, make_search_grids
from src.preprocessing import make_cv

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}


def compare_models(X, y):
    """Return per-fold metrics and unweighted fold means/sample deviations."""
    folds = list(make_cv().split(X, y))
    records = []
    for name, pipeline in make_models().items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            results = cross_validate(pipeline, X, y, cv=folds, scoring=SCORING,
                                     error_score="raise")
        for fold, (fit, valid) in enumerate(folds):
            records.append({"model": name, "fold": fold + 1,
                            "training_rows": len(fit), "validation_rows": len(valid),
                            **{metric: results[f"test_{metric}"][fold] for metric in SCORING}})
    scores = pd.DataFrame(records)
    summary = scores.groupby("model", sort=False)[list(SCORING)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return scores, summary.reset_index()


def run_comparison():
    train, _ = make_split(clean_data(load_data()))
    scores, summary = compare_models(train[FEATURES], train["Churn"])
    tables = ROOT / "outputs/tables"
    tables.mkdir(parents=True, exist_ok=True)
    scores.to_csv(tables / "baseline_folds.csv", index=False, lineterminator="\n")
    summary.to_csv(tables / "baseline_comparison.csv", index=False, lineterminator="\n")
    settings = {
        name: {"scale_numeric": name != "Random forest",
               "classifier": model["classifier"].get_params(deep=False)}
        for name, model in make_models().items()
    }
    (ROOT / "outputs/baseline_settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return scores, summary


def tune_models(X, y, grids=None):
    """Search complete pipelines; tied scores retain the first grid candidate."""
    grids = make_search_grids() if grids is None else grids
    folds = list(make_cv().split(X, y))
    candidates, selected = [], []
    for name, grid in grids.items():
        print(f"Tuning {name}...", flush=True)
        search = GridSearchCV(make_models()[name], grid, scoring=SCORING,
                              refit=False, cv=folds, n_jobs=1, error_score="raise")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            search.fit(X, y)
        result = search.cv_results_
        best = int(result["rank_test_f1"].argmin())
        for index, params in enumerate(result["params"]):
            row = {"model": name, "candidate": index + 1,
                   "parameters": json.dumps(params, sort_keys=True),
                   "selected": index == best}
            for metric in SCORING:
                row[f"{metric}_mean"] = float(result[f"mean_test_{metric}"][index])
                # GridSearchCV reports population SD; use sample SD as in Phase 3.
                values = [float(result[f"split{fold}_test_{metric}"][index]) for fold in range(5)]
                row[f"{metric}_std"] = float(pd.Series(values).std(ddof=1))
                if metric == "f1":
                    row.update({f"fold_{fold+1}_f1": value for fold, value in enumerate(values)})
            candidates.append(row)
            if index == best:
                selected.append(row.copy())
    return pd.DataFrame(candidates), pd.DataFrame(selected)


def run_tuning():
    import hashlib
    import sklearn
    from src.data import SOURCE_SHA256

    if (ROOT / "outputs/evaluation_record.json").exists():
        raise ValueError("Final evaluation exists; tuning is closed for this test split.")

    train, holdout = make_split(clean_data(load_data()))
    candidates, selected = tune_models(train[FEATURES], train["Churn"])
    tables = ROOT / "outputs/tables"
    baseline = pd.read_csv(tables / "baseline_comparison.csv").set_index("model")
    selected["baseline_f1"] = selected["model"].map(baseline["f1_mean"])
    selected["f1_change"] = selected["f1_mean"] - selected["baseline_f1"]
    candidates.to_csv(tables / "tuning_candidates.csv", index=False, lineterminator="\n")
    selected.to_csv(tables / "tuned_comparison.csv", index=False, lineterminator="\n")
    winner = selected.loc[selected["f1_mean"].idxmax()]
    configurations = {}
    for _, row in selected.iterrows():
        model = make_models()[row["model"]].set_params(**json.loads(row["parameters"]))
        configurations[row["model"]] = {
            "parameters": json.loads(row["parameters"]),
            "classifier": model["classifier"].get_params(deep=False),
            "scale_numeric": row["model"] != "Random forest",
        }
    manifest_hashes = {}
    for name, partition in [("train", train), ("test", holdout)]:
        manifest = partition[["customerID"]].copy()
        manifest.insert(0, "original_row_index", partition.index)
        manifest_hashes[name] = hashlib.sha256(
            manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    frozen = {
        "selected_model": winner["model"], "selection_metric": "mean training-CV churn F1",
        "tie_rule": "first grid candidate; first model in KNN, logistic regression, random forest order",
        "prediction_method": "classifier.predict (standard decision rule, unchanged)",
        "cv": {"n_splits": 5, "shuffle": True, "random_state": 42},
        "split": {"test_size": 0.2, "random_state": 42, "stratify": "Churn",
                  "manifest_sha256": manifest_hashes},
        "source_sha256": SOURCE_SHA256, "sklearn_version": sklearn.__version__,
        "baseline_settings_sha256": hashlib.sha256((ROOT / "outputs/baseline_settings.json").read_text(encoding="utf-8").encode()).hexdigest(),
        "features": FEATURES, "positive_class": 1, "final_test_evaluated": False,
        "experimental_settings": "baseline versus tuned; user-approved interpretation; lecturer clarification pending",
        "configurations": configurations,
    }
    (ROOT / "outputs/frozen_configuration.json").write_text(
        json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    return candidates, selected, frozen


if __name__ == "__main__":
    _, summary = run_comparison()
    print(summary.round(4).to_string(index=False))
~~~


## scripts/build_report.py

~~~text
"""Build the editable report and a complete text-source appendix from the project."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_blocks():
    blocks = []
    for folder in ["src", "scripts", "tests"]:
        for path in sorted((ROOT / folder).iterdir()):
            if path.suffix in [".py", ".ps1"]:
                blocks.append((path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8")))
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"], 1):
            if cell["cell_type"] == "code":
                source = cell["source"]
                text = "".join(source) if isinstance(source, list) else source
                blocks.append((f"{path.relative_to(ROOT).as_posix()} code cell {index} {cell['id']}", text))
    for name in ["requirements.txt", "report/requirements.txt", ".gitignore", ".gitattributes",
                 "outputs/baseline_settings.json", "outputs/frozen_configuration.json"]:
        blocks.append((name, (ROOT / name).read_text(encoding="utf-8")))
    return blocks


def main_text_count(text):
    main = text.split("<!-- END MAIN -->")[0]
    main = re.sub(r"<!--.*?-->", "", main)
    main = re.sub(r"^# .*$", "", main, flags=re.M)  # Cover title is excluded.
    return len(re.findall(r"\b\w+\b", main))


def plot_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import roc_curve

    assets = REPORT / "assets"
    assets.mkdir(exist_ok=True)
    contract = pd.read_csv(ROOT / "outputs/tables/category_churn_rates.csv")
    contract = contract.loc[contract.feature == "Contract"]
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    bars = ax.barh(contract.category, contract.churn_percent, color="#287C8E")
    ax.bar_label(bars, labels=[f"{p:.2f}%  n={n:,}" for p,n in zip(contract.churn_percent,contract.customers)], padding=4)
    ax.set(xlabel="Training churn within contract group (%)", xlim=(0,65))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(assets / "contract_churn.png", dpi=220)
    plt.close(fig)
    predictions = pd.read_csv(ROOT / "data/processed/final_predictions.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for name in ["KNN", "Logistic regression", "Random forest"]:
        fpr,tpr,_ = roc_curve(predictions.truth, predictions[f"Tuned: {name} probability"])
        ax.plot(fpr,tpr,label=name)
    ax.plot([0,1],[0,1],"k--",linewidth=0.8)
    ax.set(xlabel="False-positive rate",ylabel="Recall",xlim=(0,1),ylim=(0,1.02))
    ax.legend(fontsize=9,loc="lower right")
    fig.tight_layout()
    fig.savefig(assets / "test_roc.png", dpi=220)
    plt.close(fig)


def build():
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    source = (REPORT / "Report.md").read_text(encoding="utf-8")
    count = main_text_count(source)
    if count > 2000:
        raise ValueError(f"Main report exceeds word limit: {count}")
    document = Document()
    # Remove inherited paragraph borders, including Word's blue Title rule.
    for border in document.styles.element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.7)
    section.left_margin = section.right_margin = Inches(0.7)
    section.header_distance = section.footer_distance = Inches(0.25)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    for name, size in [("Title",25),("Heading 1",16),("Heading 2",12)]:
        style = document.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor(0,0,0)
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True
    for name,size in [("Code",9),("Source Label",10)]:
        style = document.styles.add_style(name,1)
        style.font.name,style.font.size = "Consolas",Pt(size)
        style.paragraph_format.space_after = Pt(0)
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.keep_together = False
        if name == "Source Label":
            style.font.bold = True
            style.paragraph_format.space_before = Pt(10)
            style.paragraph_format.space_after = Pt(4)
            style.paragraph_format.keep_with_next = True
    header = section.header.paragraphs[0]
    header.text = "CM2604  |  Telco customer churn"
    header.runs[0].font.size = Pt(9)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ").font.size=Pt(9)
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"),"PAGE")
    footer._p.append(field)
    document.core_properties.author="Hashini Bodhinagoda"
    document.core_properties.title="Telco customer churn classification"
    document.core_properties.subject="CM2604 Coursework Part 1 report and full text-code appendix"
    document.add_paragraph("Telco customer churn classification","Title")
    document.add_paragraph("Machine Learning Coursework Part 1")
    document.add_paragraph("Hashini Bodhinagoda\nCM2604\n16 November 2026")
    document.add_paragraph("Baseline and tuned models with final evaluation and complete source code")
    document.add_paragraph("Public project  https://github.com/hashnb/ML-coursework")
    document.add_paragraph(f"Main text: {count:,} words using a conservative alphanumeric count, including headings, captions and citations. Cover, mainly numeric tables, references and appendices are excluded under the brief's rules.")
    document.add_page_break()

    def table(headers, values, widths):
        t=document.add_table(rows=1,cols=len(headers))
        t.alignment=WD_TABLE_ALIGNMENT.CENTER
        t.autofit=False
        for column,width in zip(t.columns,widths):column.width=Inches(width)
        for cell,label,width in zip(t.rows[0].cells,headers,widths):
            cell.text=label; cell.width=Inches(width)
        repeat=OxmlElement("w:tblHeader"); t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for value in values:
            for cell,text,width in zip(t.add_row().cells,value,widths):
                cell.text=str(text); cell.width=Inches(width)
        for ri,row in enumerate(t.rows):
            no_split=OxmlElement("w:cantSplit");row._tr.get_or_add_trPr().append(no_split)
            for ci,cell in enumerate(row.cells):
                cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                props=cell._tc.get_or_add_tcPr()
                margins=OxmlElement("w:tcMar")
                for side in ["top","left","bottom","right"]:
                    item=OxmlElement("w:"+side); item.set(qn("w:w"),"80");item.set(qn("w:type"),"dxa");margins.append(item)
                props.append(margins)
                for p in cell.paragraphs:
                    p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                    if ci: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs: run.font.size=Pt(10);run.font.bold=ri==0
        document.add_paragraph().paragraph_format.space_after=Pt(0)

    for block in source.split("\n\n"):
        block=block.strip()
        if not block or block.startswith("# ") or block=="<!-- END MAIN -->": continue
        if block.startswith("## "):
            title=block[3:]
            if title=="References":document.add_page_break()
            document.add_heading(title,1)
        elif block.startswith("<!-- figure:"):
            name="contract_churn.png" if "contract" in block else "test_roc.png"
            p=document.add_paragraph();p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(REPORT/"assets"/name),width=Inches(6.6))
        elif block=="<!-- table:cv -->":
            values=[]
            for row in rows(ROOT/"outputs/tables/tuned_comparison.csv"):
                values.append([row["model"],*[f"{float(row[key]):.4f}" for key in ["baseline_f1","f1_mean","f1_std"]]])
            table(["Model","Baseline F1","Tuned F1","Tuned SD"],values,[2.8,1.4,1.4,1.4])
        elif block=="<!-- table:test -->":
            values=[]
            for row in rows(ROOT/"outputs/tables/final_results.csv"):
                label=row["configuration"].replace("Baseline: ","Base ").replace("Tuned: ","Tuned ")
                values.append([label,*[f"{float(row[key]):.4f}" for key in ["accuracy","precision","recall","f1","roc_auc","average_precision"]]])
            table(["Configuration","Acc","Prec","Recall","F1","AUC","AP"],values,[2.1,*([0.82]*6)])
        else:
            p=document.add_paragraph(block.replace("\n"," "))
            if block.startswith(("Figure ","Table ")) and len(block.split()) < 20:
                p.paragraph_format.space_after=Pt(10)
                for run in p.runs:run.font.size=Pt(10);run.italic=True
    document.add_page_break()
    document.add_heading("Appendix A Complete source code",1)
    document.add_paragraph("All project Python and PowerShell source files and every notebook code cell follow as editable text. Supporting dependency, ignore and model-configuration files are included. Notebook narration and output images remain in the notebooks; the executable code is reproduced here without alteration.")
    blocks=source_blocks()
    manifest=[];appendix=["# Complete source code\n"]
    for label,text in blocks:
        manifest.append({"source":label,"sha256":hashlib.sha256(text.encode()).hexdigest(),"lines":len(text.splitlines())})
        appendix.extend([f"\n## {label}\n", "~~~text\n"+text.rstrip("\n")+"\n~~~\n"])
        document.add_paragraph(label,"Source Label")
        for line in text.splitlines():document.add_paragraph(line,"Code")
    document.add_page_break()
    for block in (REPORT/"AI Assistance.md").read_text(encoding="utf-8").split("\n\n"):
        block=block.strip()
        if block.startswith("# "):document.add_heading(block[2:],1)
        elif block.startswith("- "):
            for line in block.splitlines():document.add_paragraph(line[2:],"List Bullet")
        elif block:document.add_paragraph(block.replace("\n"," "))
    document.save(REPORT/"ML Coursework Report.docx")
    (REPORT/"Code Appendix.md").write_text("\n".join(appendix),encoding="utf-8")
    record={"main_text_words":count,"limit":2000,"count_method":"alphanumeric tokens; includes headings, captions and citations",
            "source_blocks":manifest,"total_code_lines":sum(item["lines"] for item in manifest)}
    (REPORT/"code_manifest.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(f"Built report: {count} counted words, {len(blocks)} complete source blocks, {record['total_code_lines']} code lines.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plots",action="store_true",help="Create report figures using the ML environment")
    args=parser.parse_args()
    if args.plots:plot_figures()
    else:build()
~~~


## scripts/export_report.ps1

~~~text
param(
    [string]$InputDocx = (Join-Path $PSScriptRoot '..\report\ML Coursework Report.docx'),
    [string]$OutputPdf = (Join-Path $PSScriptRoot '..\report\ML Coursework Report.pdf')
)
$ErrorActionPreference = 'Stop'
$documentPath = [IO.Path]::GetFullPath($InputDocx)
$pdfPath = [IO.Path]::GetFullPath($OutputPdf)
if (-not (Test-Path -LiteralPath $documentPath)) { throw 'Report DOCX is missing.' }
$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $document = $word.Documents.Open($documentPath, $false, $true, $false)
    $document.Repaginate()
    $document.Fields.Update() | Out-Null
    $document.ExportAsFixedFormat($pdfPath, 17)
    Write-Output "Exported report PDF: $pdfPath"
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
        [Runtime.InteropServices.Marshal]::ReleaseComObject($document) | Out-Null
    }
    if ($null -ne $word) {
        $word.Quit()
        [Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    }
}
~~~


## scripts/run_exploration.py

~~~text
"""Run the data-exploration notebook."""

from run_notebook import run_notebook


if __name__ == "__main__":
    run_notebook("notebooks/01_data_exploration.ipynb")
~~~


## scripts/run_notebook.py

~~~text
"""Execute a project notebook with the current interpreter in a fresh kernel."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]


def run_notebook(path):
    path = ROOT / path
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [
        sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}",
    ]
    client = NotebookClient(notebook, km=manager, timeout=600,
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
        nbformat.write(notebook, path)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
    print(f"Executed {path.name} from a fresh kernel.")


if __name__ == "__main__":
    run_notebook(sys.argv[1] if len(sys.argv) > 1 else "notebooks/02_model_comparison.ipynb")
~~~


## scripts/run_preprocessing.py

~~~text
"""Check training-fold preparation with a majority-class reference."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import FEATURES, clean_data, load_data, make_split
from src.preprocessing import make_cv, make_preprocessor


def main():
    train, _ = make_split(clean_data(load_data()))
    X, y = train[FEATURES], train["Churn"]
    reference = Pipeline([
        ("preprocessing", make_preprocessor()),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    folds = list(make_cv().split(X, y))
    results = cross_validate(reference, X, y, cv=folds, scoring=scoring,
                             return_estimator=True, error_score="raise")
    table = pd.DataFrame({
        "fold": range(1, 6),
        "training_rows": [len(fit) for fit, _ in folds],
        "validation_rows": [len(valid) for _, valid in folds],
        "encoded_features": [len(model["preprocessing"].get_feature_names_out())
                             for model in results["estimator"]],
        **{metric: results[f"test_{metric}"] for metric in scoring},
    })
    path = ROOT / "outputs/tables/majority_reference.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    print(table.to_string(index=False))
    print("\nFive-fold training CV (mean and sample standard deviation):")
    print(table[list(scoring)].agg(["mean", "std"]).round(6).to_string())
    print("\nSaved outputs/tables/majority_reference.csv. Final test set not evaluated.")


if __name__ == "__main__":
    main()
~~~


## tests/test_data.py

~~~text
"""Check cleaning decisions and preserve the original holdout membership."""

import hashlib
import unittest

import pandas as pd

from src.data import FEATURES, ROOT, clean_data, load_data, make_split


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_data()
        cls.data = clean_data(cls.raw)
        cls.train, cls.test = make_split(cls.data)

    def test_source_and_cleaning(self):
        self.assertEqual(self.raw.shape, (7043, 21))
        self.assertEqual(self.data["TotalCharges"].isna().sum(), 11)
        self.assertEqual(self.data["Churn"].value_counts().to_dict(), {0: 5174, 1: 1869})
        self.assertEqual(self.data["OnlineSecurity"].eq("No internet service").sum(), 1526)
        self.assertEqual(len(FEATURES), 19)
        self.assertNotIn("customerID", FEATURES)
        self.assertNotIn("Churn", FEATURES)
        pd.testing.assert_frame_equal(load_data(), self.raw)
        self.assertTrue(self.raw["TotalCharges"].str.strip().eq("").any())

    def test_reserved_split(self):
        self.assertEqual((len(self.train), len(self.test)), (5634, 1409))
        self.assertFalse(set(self.train.customerID) & set(self.test.customerID))
        self.assertEqual(set(self.train.index) | set(self.test.index), set(self.data.index))
        self.assertEqual(self.train.Churn.value_counts().to_dict(), {0: 4139, 1: 1495})
        self.assertEqual(self.test.Churn.value_counts().to_dict(), {0: 1035, 1: 374})
        self.assertEqual(self.train.TotalCharges.isna().sum(), 8)
        expected = {
            "train": "b40bab5915da4f073e517c1552b56a724076ba055b4c01c466ef3bd74d576629",
            "test": "1778b191a462b1df1b25710b8410b7baec8fc8de1fd9814bd7d39c55eca69dd0",
        }
        for name, partition in [("train", self.train), ("test", self.test)]:
            manifest = partition[["customerID"]].copy()
            manifest.insert(0, "original_row_index", partition.index)
            contents = manifest.to_csv(index=False, lineterminator="\n").encode()
            self.assertEqual(hashlib.sha256(contents).hexdigest(), expected[name])
            saved = ROOT / "data/splits" / f"{name}_rows.csv"
            if saved.exists():
                self.assertEqual(saved.read_bytes(), contents)

    def test_invalid_values_are_rejected(self):
        for column, value in [("Churn", "Unknown"), ("tenure", "bad"),
                              ("MonthlyCharges", ""), ("TotalCharges", "bad")]:
            with self.subTest(column=column):
                invalid = self.raw.copy()
                invalid.loc[0, column] = value
                with self.assertRaises(ValueError):
                    clean_data(invalid)

    def test_duplicate_customers_are_rejected(self):
        invalid = self.raw.copy()
        invalid.loc[1, "customerID"] = invalid.loc[0, "customerID"]
        with self.assertRaisesRegex(ValueError, "Duplicate customer"):
            clean_data(invalid)


if __name__ == "__main__":
    unittest.main()
~~~


## tests/test_evaluate.py

~~~text
"""Check metric direction, subgroup denominators and the frozen configuration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data import FEATURES
from src.evaluate import fixed_models, prediction_metrics, read_frozen, subgroup_errors, synthetic_customer


class EvaluationTests(unittest.TestCase):
    def test_known_errors_and_probability_metrics(self):
        metrics = prediction_metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.8])
        for key in ["tn", "fp", "fn", "tp"]:
            self.assertEqual(metrics[key], 1)
        for key in ["accuracy", "precision", "recall", "f1"]:
            self.assertEqual(metrics[key], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["average_precision"], 5 / 6)

    def test_subgroup_denominators_and_absent_class(self):
        frame = pd.DataFrame({"gender": ["Female", "Female", "Male", "Male"],
                              "SeniorCitizen": ["0", "1", "0", "1"], "Churn": [0, 0, 1, 1]})
        groups = subgroup_errors(frame, [0, 1, 0, 1])
        female = groups.loc[(groups.feature == "gender") & (groups.group == "Female")].iloc[0]
        self.assertTrue(np.isnan(female.recall))
        self.assertEqual(female.false_positive_rate, 0.5)
        self.assertTrue(groups.groupby("feature").customers.sum().eq(4).all())
        self.assertTrue((groups[["tn", "fp", "fn", "tp"]].sum(axis=1) == groups.customers).all())

    def test_frozen_selection_and_demo_schema(self):
        frozen, baselines = read_frozen()
        models = fixed_models(frozen, baselines)
        self.assertEqual(len(models), 7)
        self.assertEqual(frozen["selected_model"], "KNN")
        self.assertEqual(models["Tuned: KNN"]["classifier"].n_neighbors, 25)
        self.assertEqual(models["Tuned: KNN"]["classifier"].weights, "uniform")
        self.assertEqual(set(synthetic_customer()), set(FEATURES))
        for pipeline in models.values():
            self.assertFalse(hasattr(pipeline["preprocessing"], "transformers_"))

    def test_changed_snapshot_and_post_test_search_are_rejected(self):
        from src.train import run_tuning
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "outputs").mkdir()
            (root / "outputs/frozen_configuration.json").write_text("{}", encoding="utf-8")
            with patch("src.evaluate.ROOT", root):
                with self.assertRaisesRegex(ValueError, "frozen configuration changed"):
                    read_frozen()
            (root / "outputs/evaluation_record.json").write_text("{}", encoding="utf-8")
            with patch("src.train.ROOT", root):
                with self.assertRaisesRegex(ValueError, "tuning is closed"):
                    run_tuning()


if __name__ == "__main__":
    unittest.main()
~~~


## tests/test_models.py

~~~text
"""Check baseline roles and independently reproduce fold metric calculations."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.data import FEATURES, clean_data, load_data, make_split
from src.models import make_models
from src.preprocessing import make_cv
from src.train import compare_models


class ModelTests(unittest.TestCase):
    def test_pipeline_roles_and_fresh_instances(self):
        models = make_models()
        self.assertEqual(set(models), {"Majority reference", "KNN", "Logistic regression", "Random forest"})
        for name, model in models.items():
            self.assertFalse(hasattr(model["preprocessing"], "transformers_"))
            numeric = model["preprocessing"].transformers[0][1]
            self.assertEqual("scaler" in numeric.named_steps, name != "Random forest")
            self.assertIsNot(model, make_models()[name])

    def test_scores_match_independent_predictions(self):
        train, _ = make_split(clean_data(load_data()))
        sample = train.iloc[:250]
        X, y = sample[FEATURES], sample.Churn
        scores, summary = compare_models(X, y)
        self.assertEqual(len(scores), 20)
        self.assertEqual(len(summary), 4)
        for name, model in make_models().items():
            for fold, (fit, valid) in enumerate(make_cv().split(X, y), 1):
                fitted = clone(model).fit(X.iloc[fit], y.iloc[fit])
                prediction = fitted.predict(X.iloc[valid])
                positive = list(fitted.classes_).index(1)
                probability = fitted.predict_proba(X.iloc[valid])[:, positive]
                truth = y.iloc[valid]
                expected = [accuracy_score(truth, prediction),
                            precision_score(truth, prediction, zero_division=0),
                            recall_score(truth, prediction, zero_division=0),
                            f1_score(truth, prediction, zero_division=0),
                            roc_auc_score(truth, probability)]
                row = scores.loc[(scores.model == name) & (scores.fold == fold)].iloc[0]
                np.testing.assert_allclose(row[["accuracy", "precision", "recall", "f1", "roc_auc"]].astype(float), expected)
            rows = scores.loc[scores.model == name]
            result = summary.loc[summary.model == name].iloc[0]
            self.assertAlmostEqual(result.f1_mean, rows.f1.mean())
            self.assertAlmostEqual(result.f1_std, rows.f1.std(ddof=1))


if __name__ == "__main__":
    unittest.main()
~~~


## tests/test_preprocessing.py

~~~text
"""Exercise missing values, new categories and isolation of validation folds."""

import unittest

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.data import FEATURES, NUMERIC_FEATURES, clean_data, load_data, make_split
from src.preprocessing import make_cv, make_preprocessor


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, _ = make_split(clean_data(load_data()))
        cls.X, cls.y = train[FEATURES], train["Churn"]

    def test_missing_totals_and_unseen_categories(self):
        fit = self.X.iloc[:100].copy()
        validation = self.X.iloc[100:102].copy()
        validation.loc[:, "TotalCharges"] = np.nan
        validation.loc[:, "Contract"] = "Unseen contract"
        for scale in [True, False]:
            with self.subTest(scale=scale):
                prep = make_preprocessor(scale)
                training_values = prep.fit_transform(fit)
                medians = prep.named_transformers_["numeric"]["imputer"].statistics_.copy()
                validation_values = prep.transform(validation)
                self.assertTrue(np.isfinite(validation_values).all())
                self.assertEqual(training_values.shape[1], validation_values.shape[1])
                encoder = prep.named_transformers_["categorical"]
                self.assertNotIn("Unseen contract", encoder.categories_[13])
                np.testing.assert_array_equal(medians, prep.named_transformers_["numeric"]["imputer"].statistics_)
                np.testing.assert_allclose(medians, fit[NUMERIC_FEATURES].median())

    def test_numeric_scaling_and_predictor_roles(self):
        scaled = make_preprocessor()
        unscaled = make_preprocessor(False)
        a = scaled.fit_transform(self.X)
        b = unscaled.fit_transform(self.X)
        np.testing.assert_allclose(a[:, :3].mean(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(a[:, :3].std(axis=0), 1, atol=1e-10)
        expected = self.X[NUMERIC_FEATURES].fillna(self.X[NUMERIC_FEATURES].median())
        np.testing.assert_allclose(b[:, :3], expected)
        self.assertEqual(a.shape, b.shape)
        names = scaled.get_feature_names_out()
        self.assertTrue(any("SeniorCitizen_0" in name for name in names))
        self.assertTrue(any("No internet service" in name for name in names))
        self.assertFalse(any("customerID" in name or "Churn" in name for name in names))

    def test_cv_learns_only_from_each_fit_partition(self):
        model = Pipeline([("preprocessing", make_preprocessor()),
                          ("classifier", DummyClassifier(strategy="most_frequent"))])
        folds = list(make_cv().split(self.X, self.y))
        outcome = cross_validate(model, self.X, self.y, cv=folds,
                                 return_estimator=True, error_score="raise")
        self.assertFalse(hasattr(model["preprocessing"], "transformers_"))
        for (fit, valid), fitted in zip(folds, outcome["estimator"]):
            self.assertFalse(set(fit) & set(valid))
            numeric = fitted["preprocessing"].named_transformers_["numeric"]
            expected = self.X.iloc[fit][NUMERIC_FEATURES]
            np.testing.assert_allclose(numeric["imputer"].statistics_, expected.median())
            np.testing.assert_allclose(numeric["scaler"].mean_, expected.fillna(expected.median()).mean())
            self.assertTrue(np.isfinite(fitted["preprocessing"].transform(self.X.iloc[valid])).all())

    def test_folds_repeat_and_cover_training_once(self):
        first = list(make_cv().split(self.X, self.y))
        second = list(make_cv().split(self.X, self.y))
        for (a, b), (c, d) in zip(first, second):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
            self.assertEqual(self.y.iloc[b].sum(), 299)
        validation = np.concatenate([valid for _, valid in first])
        np.testing.assert_array_equal(np.sort(validation), np.arange(len(self.X)))


if __name__ == "__main__":
    unittest.main()
~~~


## tests/test_tuning.py

~~~text
"""Check grid coverage, selected candidates and fold-score aggregation."""

import json
import unittest

import numpy as np
from sklearn.model_selection import cross_val_score

from src.data import FEATURES, clean_data, load_data, make_split
from src.models import make_models, make_search_grids
from src.preprocessing import make_cv
from src.train import SCORING, tune_models


class TuningTests(unittest.TestCase):
    def test_grids_include_baselines(self):
        for name, grid in make_search_grids().items():
            baseline = make_models()[name].get_params()
            for parameter, choices in grid.items():
                self.assertIn(baseline[parameter], choices)

    def test_selection_and_independent_fold_scores(self):
        train, _ = make_split(clean_data(load_data()))
        sample = train.iloc[:200]
        X, y = sample[FEATURES], sample.Churn
        grids = {"KNN": {"classifier__n_neighbors": [5, 15]},
                 "Logistic regression": {"classifier__C": [0.1, 1]},
                 "Random forest": {"classifier__n_estimators": [10],
                                   "classifier__max_depth": [4, 8]}}
        candidates, selected = tune_models(X, y, grids)
        self.assertEqual((len(candidates), len(selected)), (6, 3))
        for _, row in selected.iterrows():
            rows = candidates.loc[candidates.model == row.model]
            self.assertEqual(row.candidate, rows.loc[rows.f1_mean.idxmax()].candidate)
            self.assertEqual(rows.selected.sum(), 1)
            model = make_models()[row.model].set_params(**json.loads(row.parameters))
            scores = cross_val_score(model, X, y, cv=make_cv(), scoring=SCORING["f1"], error_score="raise")
            np.testing.assert_allclose(scores, row[[f"fold_{i}_f1" for i in range(1, 6)]].astype(float))
            self.assertAlmostEqual(row.f1_mean, scores.mean())
            self.assertAlmostEqual(row.f1_std, scores.std(ddof=1))


if __name__ == "__main__":
    unittest.main()
~~~


## notebooks/01_data_exploration.ipynb code cell 2 explore-02

~~~text
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.data import load_data, clean_data, make_split, NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES

FIGURES = ROOT / "outputs/figures"
TABLES = ROOT / "outputs/tables"
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
COLORS = ["#287C8E", "#C65E46"]
plt.rcParams.update({"font.size": 10, "figure.dpi": 110})
~~~


## notebooks/01_data_exploration.ipynb code cell 4 explore-04

~~~text
raw = load_data()
assert raw.shape == (7043, 21)
inspection = pd.Series({
    "rows": len(raw),
    "columns": len(raw.columns),
    "duplicate rows": raw.duplicated().sum(),
    "duplicate customer IDs": raw["customerID"].str.strip().duplicated().sum(),
    "repeated predictor profiles": raw.drop(columns=["customerID", "Churn"]).duplicated().sum(),
    "blank TotalCharges": raw["TotalCharges"].str.strip().eq("").sum(),
})
display(inspection.to_frame("count"))
inspection.to_csv(TABLES / "data_quality.csv", header=["count"])
~~~


## notebooks/01_data_exploration.ipynb code cell 6 explore-06

~~~text
data = clean_data(raw)
assert data.loc[data["TotalCharges"].isna(), "tenure"].eq(0).all()
assert data["TotalCharges"].isna().sum() == 11

column_summary = pd.DataFrame({
    "type": data.dtypes.astype(str),
    "missing": data.isna().sum(),
})
column_summary["role"] = "categorical predictor"
column_summary.loc[NUMERIC_FEATURES, "role"] = "numeric predictor"
column_summary.loc["customerID", "role"] = "identifier, excluded"
column_summary.loc["Churn", "role"] = "target, excluded from predictors"
display(column_summary)
column_summary.to_csv(TABLES / "columns.csv", index_label="column")
print("Numeric predictors:", NUMERIC_FEATURES)
print("Categorical predictors:", CATEGORICAL_FEATURES)
~~~


## notebooks/01_data_exploration.ipynb code cell 8 explore-08

~~~text
train, test = make_split(data)
assert len(train) == 5634 and len(test) == 1409
assert not (set(train["customerID"]) & set(test["customerID"]))
assert len(train) + len(test) == len(data)
X_train = train[FEATURES].copy()
y_train = train["Churn"].copy()
assert "customerID" not in X_train and "Churn" not in X_train
assert X_train["TotalCharges"].isna().sum() == 8
display(pd.DataFrame({
    "partition": ["training", "reserved test"],
    "rows": [len(train), len(test)],
}))
del test  # Further analysis uses training data only.
~~~


## notebooks/01_data_exploration.ipynb code cell 10 explore-10

~~~text
class_balance = y_train.value_counts().reindex([0, 1]).rename_axis("Churn").to_frame("customers")
class_balance["percent"] = class_balance["customers"] / len(train) * 100
display(class_balance.round(2))
class_balance.to_csv(TABLES / "class_balance.csv")

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["Stayed (0)", "Churned (1)"], class_balance["customers"], color=COLORS)
ax.bar_label(bars, labels=[f"{n:,} ({p:.1f}%)" for n, p in class_balance.itertuples(index=False)], padding=5)
ax.set(title="Training class balance", ylabel="Customers", ylim=(0, 4700))
fig.tight_layout()
fig.savefig(FIGURES / "class_balance.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/01_data_exploration.ipynb code cell 13 explore-13

~~~text
numeric_summary = X_train[NUMERIC_FEATURES].describe().T
display(numeric_summary.round(2))
numeric_summary.to_csv(TABLES / "numeric_summary.csv", index_label="feature")
medians = train.groupby("Churn")[NUMERIC_FEATURES].median()
display(medians.round(2))
medians.to_csv(TABLES / "numeric_medians_by_churn.csv")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
labels = ["Tenure (months)", "Monthly charges (source units)", "Total charges (source units)"]
for ax, column, label in zip(axes, NUMERIC_FEATURES, labels):
    values = [train.loc[train["Churn"].eq(target), column].dropna() for target in [0, 1]]
    ax.hist(values, bins=20, density=True, color=COLORS, alpha=0.65, label=["Stayed", "Churned"])
    ax.set(xlabel=label, ylabel="Density")
axes[0].legend()
fig.suptitle("Numeric distributions in training data")
fig.tight_layout()
fig.savefig(FIGURES / "numeric_distributions.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/01_data_exploration.ipynb code cell 16 explore-16

~~~text
category_tables = []
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, column in zip(axes.flat, ["Contract", "InternetService", "PaymentMethod", "TechSupport"]):
    rates = train.groupby(column)["Churn"].agg(customers="size", churned="sum", churn_rate="mean")
    rates["churn_percent"] = rates.pop("churn_rate") * 100
    category_tables.append(rates.reset_index().rename(columns={column: "category"}).assign(feature=column))
    bars = ax.barh(rates.index, rates["churn_percent"], color=COLORS[0])
    ax.bar_label(bars, labels=[f"{p:.1f}% (n={n:,})" for n, p in zip(rates["customers"], rates["churn_percent"])], padding=4, fontsize=9)
    ax.set(title=column, xlabel="Churn within group (%)", xlim=(0, 65))
    ax.invert_yaxis()
fig.suptitle("Category churn rates in training data")
fig.tight_layout()
fig.savefig(FIGURES / "category_churn_rates.png", dpi=160)
plt.show()
plt.close(fig)

category_rates = pd.concat(category_tables, ignore_index=True)
category_rates = category_rates[["feature", "category", "customers", "churned", "churn_percent"]]
category_rates.to_csv(TABLES / "category_churn_rates.csv", index=False)
display(category_rates.round(2))
~~~


## notebooks/01_data_exploration.ipynb code cell 19 explore-19

~~~text
correlations = X_train[NUMERIC_FEATURES].corr()
display(correlations.round(3))
correlations.to_csv(TABLES / "numeric_correlations.csv", index_label="feature")
fig, ax = plt.subplots(figsize=(6, 4.8))
plot = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(3), NUMERIC_FEATURES, rotation=20, ha="right")
ax.set_yticks(range(3), NUMERIC_FEATURES)
for row in range(3):
    for column in range(3):
        value = correlations.iloc[row, column]
        ax.text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.7 else "black")
ax.set_title("Training numeric correlations")
fig.colorbar(plot, ax=ax, label="Pearson r")
fig.tight_layout()
fig.savefig(FIGURES / "numeric_correlations.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/02_model_comparison.ipynb code cell 2 baseline-02

~~~text
from pathlib import Path
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.models import make_models
from src.train import run_comparison, SCORING
~~~


## notebooks/02_model_comparison.ipynb code cell 4 baseline-04

~~~text
settings = pd.DataFrame([
    ["Majority reference", "Most frequent class", "Yes"],
    ["KNN", "5 neighbours; uniform votes; Euclidean distance; brute search", "Yes"],
    ["Logistic regression", "C=1; L2; lbfgs; max_iter=1000; tol=0.0001", "Yes"],
    ["Random forest", "100 trees; Gini; unlimited depth; sqrt features; bootstrap; seed=42", "No"],
], columns=["model", "baseline settings", "numeric scaling"])
display(settings)
~~~


## notebooks/02_model_comparison.ipynb code cell 6 baseline-06

~~~text
# Development scores were saved before final evaluation; do not repeat selection here.
fold_scores = pd.read_csv(ROOT / "outputs/tables/baseline_folds.csv")
summary = pd.read_csv(ROOT / "outputs/tables/baseline_comparison.csv")
assert len(fold_scores) == 20 and len(summary) == 4
assert fold_scores.groupby("model")["validation_rows"].sum().eq(5634).all()
display(summary.round(4))
display(fold_scores.round(4))
~~~


## notebooks/02_model_comparison.ipynb code cell 8 baseline-08

~~~text
fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.barh(summary["model"], summary["f1_mean"], xerr=summary["f1_std"],
               color=["#999999", "#287C8E", "#C65E46", "#52814E"], capsize=4)
ax.bar_label(bars, labels=[f"{value:.3f}" for value in summary["f1_mean"]], padding=32)
ax.set(xlabel="Mean validation churn F1", xlim=(0, 0.8),
       title="Baseline comparison: five-fold training CV")
ax.invert_yaxis()
fig.tight_layout()
figure = ROOT / "outputs/figures/baseline_comparison.png"
figure.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure, dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/02_model_comparison.ipynb code cell 11 tuning-02

~~~text
# Load the completed Phase 4 search and immutable choice.
candidates = pd.read_csv(ROOT / "outputs/tables/tuning_candidates.csv")
tuned = pd.read_csv(ROOT / "outputs/tables/tuned_comparison.csv")
frozen = json.loads((ROOT / "outputs/frozen_configuration.json").read_text())
assert len(candidates) == 18 and len(tuned) == 3
display(tuned[["model", "parameters", "baseline_f1", "f1_mean", "f1_std", "f1_change",
               "accuracy_mean", "precision_mean", "recall_mean", "roc_auc_mean"]].round(4))
print("Frozen selected model:", frozen["selected_model"])
print("Prediction method:", frozen["prediction_method"])
~~~


## notebooks/02_model_comparison.ipynb code cell 13 tuning-04

~~~text
fig, ax = plt.subplots(figsize=(9, 4.5))
x = list(range(len(tuned)))
ax.bar([i - 0.18 for i in x], tuned["baseline_f1"], width=0.36,
       label="Baseline", color="#287C8E")
ax.bar([i + 0.18 for i in x], tuned["f1_mean"], width=0.36,
       yerr=tuned["f1_std"], capsize=4, label="Tuned", color="#C65E46")
ax.set_xticks(x, tuned["model"])
ax.set(ylabel="Mean training-CV churn F1", ylim=(0, 0.8),
       title="Baseline versus tuned: same training folds")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "outputs/figures/tuned_comparison.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/02_model_comparison.ipynb code cell 16 final-02

~~~text
from src.evaluate import run_evaluation
final_results, subgroup_results, final_predictions, selected_model, demo = run_evaluation()
display(final_results.round(4))
chosen_label = "Tuned: " + frozen["selected_model"]
chosen = final_results.set_index("configuration").loc[chosen_label]
print("Selected before test evaluation:", chosen_label)
print("False alarms:", int(chosen.fp), "; missed churners:", int(chosen.fn))
~~~


## notebooks/02_model_comparison.ipynb code cell 18 final-04

~~~text
import numpy as np
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
for ax, (_, row) in zip(axes.flat, final_results.loc[~final_results.configuration.str.contains("Majority")].iterrows()):
    matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1409)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i,j] > 700 else "black")
    ax.set_xticks([0,1], ["Stayed", "Churned"])
    ax.set_yticks([0,1], ["Stayed", "Churned"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=row.configuration)
fig.suptitle("Reserved-test confusion matrices")
fig.tight_layout()
fig.savefig(ROOT / "outputs/figures/final_confusion_matrices.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/02_model_comparison.ipynb code cell 20 final-06

~~~text
from sklearn.metrics import roc_curve, precision_recall_curve
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for label in final_results.configuration:
    if "Majority" in label:
        continue
    probability = final_predictions[label + " probability"]
    truth = final_predictions["truth"]
    fpr, tpr, _ = roc_curve(truth, probability)
    precision, recall, _ = precision_recall_curve(truth, probability)
    axes[0].plot(fpr, tpr, label=label)
    axes[1].plot(recall, precision, label=label)
axes[0].plot([0,1], [0,1], "k--", linewidth=1)
axes[1].axhline(final_predictions.truth.mean(), color="black", linestyle="--", label="Test churn proportion")
axes[0].set(xlabel="False-positive rate", ylabel="Recall", title="Test ROC curves", xlim=(0,1), ylim=(0,1.02))
axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall curves", xlim=(0,1), ylim=(0,1.02))
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "outputs/figures/final_probability_curves.png", dpi=160)
plt.show()
plt.close(fig)
~~~


## notebooks/02_model_comparison.ipynb code cell 22 final-08

~~~text
display(subgroup_results.round(4))
~~~


## notebooks/02_model_comparison.ipynb code cell 24 final-10

~~~text
example = pd.DataFrame([demo["inputs"]])[frozen["features"]]
display(example.T.rename(columns={0: "synthetic input"}))
print("Model:", demo["model"])
print("Prediction:", "Churn" if demo["predicted_class"] == 1 else "Stay")
print("Churn score:", demo["churn_score"])
assert int(selected_model.predict(example)[0]) == demo["predicted_class"]
~~~


## requirements.txt

~~~text
pandas==3.0.1
numpy==2.3.5
matplotlib==3.11.2
scikit-learn==1.9.1
nbformat==5.11.1
nbclient==0.11.0
ipykernel==7.4.0
~~~


## report/requirements.txt

~~~text
python-docx==1.2.0
~~~


## .gitignore

~~~text
.venv*/
__pycache__/
.ipynb_checkpoints/
data/raw/
data/processed/
data/splits/
*.zip
*.log
~~~


## .gitattributes

~~~text
* text=auto eol=lf
*.png binary
~~~


## outputs/baseline_settings.json

~~~text
{
  "Majority reference": {
    "scale_numeric": true,
    "classifier": {
      "constant": null,
      "random_state": null,
      "strategy": "most_frequent"
    }
  },
  "KNN": {
    "scale_numeric": true,
    "classifier": {
      "algorithm": "brute",
      "leaf_size": 30,
      "metric": "minkowski",
      "metric_params": null,
      "n_jobs": 1,
      "n_neighbors": 5,
      "p": 2,
      "weights": "uniform"
    }
  },
  "Logistic regression": {
    "scale_numeric": true,
    "classifier": {
      "C": 1.0,
      "class_weight": null,
      "dual": false,
      "fit_intercept": true,
      "intercept_scaling": 1,
      "l1_ratio": 0.0,
      "max_iter": 1000,
      "n_jobs": null,
      "penalty": "deprecated",
      "random_state": 42,
      "solver": "lbfgs",
      "tol": 0.0001,
      "verbose": 0,
      "warm_start": false
    }
  },
  "Random forest": {
    "scale_numeric": false,
    "classifier": {
      "bootstrap": true,
      "ccp_alpha": 0.0,
      "class_weight": null,
      "criterion": "gini",
      "max_depth": null,
      "max_features": "sqrt",
      "max_leaf_nodes": null,
      "max_samples": null,
      "min_impurity_decrease": 0.0,
      "min_samples_leaf": 1,
      "min_samples_split": 2,
      "min_weight_fraction_leaf": 0.0,
      "monotonic_cst": null,
      "n_estimators": 100,
      "n_jobs": 1,
      "oob_score": false,
      "random_state": 42,
      "verbose": 0,
      "warm_start": false
    }
  }
}
~~~


## outputs/frozen_configuration.json

~~~text
{
  "selected_model": "KNN",
  "selection_metric": "mean training-CV churn F1",
  "tie_rule": "first grid candidate; first model in KNN, logistic regression, random forest order",
  "prediction_method": "classifier.predict (standard decision rule, unchanged)",
  "cv": {
    "n_splits": 5,
    "shuffle": true,
    "random_state": 42
  },
  "split": {
    "test_size": 0.2,
    "random_state": 42,
    "stratify": "Churn",
    "manifest_sha256": {
      "train": "b40bab5915da4f073e517c1552b56a724076ba055b4c01c466ef3bd74d576629",
      "test": "1778b191a462b1df1b25710b8410b7baec8fc8de1fd9814bd7d39c55eca69dd0"
    }
  },
  "source_sha256": "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a",
  "sklearn_version": "1.9.1",
  "baseline_settings_sha256": "498a2d291601320ee17d28bd6fbdfe04912e7df32d852a08cfbed2c68a18da47",
  "features": [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
  ],
  "positive_class": 1,
  "final_test_evaluated": false,
  "experimental_settings": "baseline versus tuned; user-approved interpretation; lecturer clarification pending",
  "configurations": {
    "KNN": {
      "parameters": {
        "classifier__n_neighbors": 25,
        "classifier__weights": "uniform"
      },
      "classifier": {
        "algorithm": "brute",
        "leaf_size": 30,
        "metric": "minkowski",
        "metric_params": null,
        "n_jobs": 1,
        "n_neighbors": 25,
        "p": 2,
        "weights": "uniform"
      },
      "scale_numeric": true
    },
    "Logistic regression": {
      "parameters": {
        "classifier__C": 10.0
      },
      "classifier": {
        "C": 10.0,
        "class_weight": null,
        "dual": false,
        "fit_intercept": true,
        "intercept_scaling": 1,
        "l1_ratio": 0.0,
        "max_iter": 1000,
        "n_jobs": null,
        "penalty": "deprecated",
        "random_state": 42,
        "solver": "lbfgs",
        "tol": 0.0001,
        "verbose": 0,
        "warm_start": false
      },
      "scale_numeric": true
    },
    "Random forest": {
      "parameters": {
        "classifier__max_depth": 8,
        "classifier__min_samples_leaf": 5,
        "classifier__n_estimators": 100
      },
      "classifier": {
        "bootstrap": true,
        "ccp_alpha": 0.0,
        "class_weight": null,
        "criterion": "gini",
        "max_depth": 8,
        "max_features": "sqrt",
        "max_leaf_nodes": null,
        "max_samples": null,
        "min_impurity_decrease": 0.0,
        "min_samples_leaf": 5,
        "min_samples_split": 2,
        "min_weight_fraction_leaf": 0.0,
        "monotonic_cst": null,
        "n_estimators": 100,
        "n_jobs": 1,
        "oob_score": false,
        "random_state": 42,
        "verbose": 0,
        "warm_start": false
      },
      "scale_numeric": false
    }
  }
}
~~~
