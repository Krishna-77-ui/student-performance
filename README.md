# Student Performance Prediction

Predicts whether a student will **PASS** (final grade >= 10) or **FAIL**, with a web app.

## How to run (nothing to download, nothing to train)
1. Unzip the folder and open it in VS Code (**File > Open Folder**).
2. Open `run.py` and press the **Run** button (or in the terminal: `python run.py`).
   On Windows you can also double-click `run.bat`.

That is all. `run.py` installs any missing package by itself, then opens the app in your browser.
Stop it with **Ctrl+C** in the terminal.

The dataset (`data/student-mat.csv`) and the trained models (`models/`) are already included.

> If your scikit-learn version differs from the one used to train the bundled models, the app
> retrains them automatically on the first start (about 1-2 minutes, shown in the terminal and
> the app). After that it starts instantly.

## What is inside the app
| Tab | What it does |
|---|---|
| Predict | Fill in a student (or pick a quick example) and get PASS/FAIL, probabilities, risk level, advice and a what-if table |
| Batch CSV | Upload many students, get predictions, download the result |
| Data explorer | Charts of the dataset: grade distribution, pass rate by any feature, correlations |
| Model performance | Cross-validated model comparison, hold-out test, confusion matrix, ROC curve, feature importance |
| About | Method and limitations |

Two prediction modes (sidebar): **with grades** (G1, G2) and **early warning** (no grades).

## Results (real numbers from the bundled models)
Repeated 5-fold cross-validation (2 repeats), 395 students, always-PASS baseline = 67.1 % accuracy.

| Mode | Best model | Accuracy | Balanced acc. | ROC-AUC |
|---|---|---|---|---|
| With grades | Soft-voting ensemble | 91.8 % | 91.6 % | 0.979 |
| Early warning (no grades) | Soft-voting ensemble | 69.6 % | 63.2 % | 0.702 |

Without grades the task is genuinely hard on this dataset, so early-warning mode is a rough
screening signal only.

## Project files
```text
run.py            <- start here (installs packages + launches the app)
app.py            web app
core.py           data preparation, model comparison, training, loading
config.py         paths and description of the 30 input features
train.py          OPTIONAL retraining (python train.py)
data/             student-mat.csv (UCI Student Performance dataset)
models/           trained models + metrics.json
sample_input.csv  example file for the Batch tab
tests/            pytest tests
```

## Why not AutoGluon any more?
AutoGluon is a very large install that often fails on Windows and on newer Python versions.
This version does the same job (compares many models, ensembles the best ones) using only
scikit-learn, which installs everywhere.

## Viva questions
**Why is G3 not used as an input?** It is the answer (data leakage).

**Why compare with an always-PASS baseline?** 67 % of students pass, so a model that always says
PASS already gets 67 %.

**Why select by ROC-AUC, not accuracy?** With imbalanced classes accuracy rewards predicting
the majority class; ROC-AUC measures how well students are ranked by risk.

**Why cross-validation?** The hold-out set has only 79 students; cross-validation uses every
student for testing and is more reliable.

**Why is early-warning accuracy low?** Earlier grades (G1, G2) are the strongest predictors; without
them only weak signals remain (lifestyle, background).

**What is a soft-voting ensemble?** Several models vote and their predicted probabilities are averaged.

## Responsible use
Educational demo. Small dataset from two Portuguese schools; may contain bias. Predictions can
be wrong and must not be the only basis for academic decisions.
