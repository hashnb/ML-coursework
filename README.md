# Telco customer churn

CM2604 Machine Learning coursework. This project compares K-Nearest Neighbours (KNN), logistic regression and random forest on the Telco Customer Churn dataset.

## Run the notebooks

Use Python 3.12. From the project folder in PowerShell, create the environment if it is missing and install the pinned dependencies:

~~~powershell
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
~~~

Open the project folder in VS Code or another Jupyter notebook editor and select the Python interpreter in .venv312. Run all cells in notebooks/01_data_exploration.ipynb, then in notebooks/02_model_comparison.ipynb. The first notebook checks and explores the data. The second loads the saved validation comparisons and reruns the test evaluation with the fixed model settings.

The loader downloads the [Telco Customer Churn CSV](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) if it is missing and verifies its SHA-256 hash. If automatic download is unavailable, extract WA_Fn-UseC_-Telco-Customer-Churn.csv to data/raw/ and rerun.

## Files and results

- notebooks/ contains the exploration, model comparison and synthetic prediction demonstration.
- src/ contains the data loader, preprocessing, classifiers, training and evaluation code.
- outputs/ holds the fixed evaluation settings and validation tables. The notebooks save their figures and result tables here when run.
- data/raw/ and data/processed/ hold local data and predictions. Git excludes both folders.

We selected KNN with 25 neighbours by mean cross-validation churn F1 before checking the test set. On the 1,409 reserved customers it achieved 78.42% accuracy and 0.5824 F1. Logistic regression achieved 0.6040 test F1. The evaluation keeps the original KNN choice and prediction rule.
