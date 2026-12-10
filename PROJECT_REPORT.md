# Student Performance Prediction using Machine Learning

## Abstract
This project predicts whether a secondary-school student will pass or fail from demographic,
family, study and attendance data and, optionally, earlier grades. Several scikit-learn models
are compared with repeated cross-validation and the best one is deployed in a Streamlit web app
with single-student, what-if, batch and model-insight views.

## 1. Introduction
Schools hold a lot of student data. Machine learning can reveal patterns in it and help staff
decide where extra support is most needed.

## 2. Problem statement
Build a system that predicts a student's final outcome (PASS or FAIL) and presents it in an
easy-to-use application.

## 3. Objectives
1. Prepare the UCI Student Performance dataset.
2. Convert the final grade G3 into a PASS/FAIL target.
3. Engineer additional features.
4. Compare several models against a baseline with cross-validation.
5. Evaluate the selected model on unseen data and explain it with feature importance.
6. Study two scenarios: with previous grades and early warning without them.
7. Deliver a web application for single and batch predictions.

## 4. Dataset
UCI Student Performance (Mathematics course): 395 students, 33 attributes, no missing values.
`G3 >= 10` is PASS (265 students, 67.1 %), otherwise FAIL (130 students). G3 is never used as an
input feature.

## 5. Technologies
Python, Pandas, NumPy, scikit-learn, Matplotlib, Streamlit, Joblib, Pytest.

## 6. Methodology
1. Load and validate data; create the target; remove G3.
2. Feature engineering: `parent_edu`, `alcohol_total`, `has_failures`, `grade_avg`, `grade_trend`.
3. Preprocessing: one-hot encoding of categorical columns, standardisation of numeric columns.
4. Models: Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, calibrated SVM,
   and a soft-voting ensemble of the three best, plus an always-PASS baseline.
   Class weights are balanced so that failing students are not ignored.
5. Selection: repeated stratified 5-fold cross-validation (2 repeats); best ROC-AUC wins.
6. Hold-out check: stratified 80/20 split, model refit on the 80 %.
7. Explainability: permutation feature importance on the hold-out set.
8. Deployment model: the winner is refitted on all 395 students.

## 7. Results

### Scenario A - with previous grades (G1, G2)
| Model | Accuracy | Balanced acc. | F1 (PASS) | ROC-AUC |
|---|---|---|---|---|
| Majority class baseline | 67.1 % | 50.0 % | 0.803 | 0.500 |
| Logistic Regression | 92.3 % | 93.0 % | 0.940 | 0.978 |
| Random Forest | 91.0 % | 91.5 % | 0.931 | 0.975 |
| Extra Trees | 87.8 % | 86.6 % | 0.909 | 0.957 |
| Gradient Boosting | 90.9 % | 89.8 % | 0.932 | 0.973 |
| SVM (RBF, calibrated) | 89.1 % | 87.4 % | 0.919 | 0.966 |
| **Soft-voting ensemble (selected)** | 91.8 % | 91.6 % | 0.938 | 0.979 |

Hold-out (79 students): accuracy 87.3 %, recall of FAIL 92.3 %, ROC-AUC 0.953.
Most important features: G2, grade_avg, G1.

### Scenario B - early warning (no grades)
| Model | Accuracy | Balanced acc. | F1 (PASS) | ROC-AUC |
|---|---|---|---|---|
| Majority class baseline | 67.1 % | 50.0 % | 0.803 | 0.500 |
| Logistic Regression | 65.1 % | 62.0 % | 0.731 | 0.689 |
| Random Forest | 69.5 % | 64.9 % | 0.774 | 0.698 |
| Extra Trees | 70.4 % | 64.7 % | 0.786 | 0.688 |
| Gradient Boosting | 70.3 % | 61.3 % | 0.798 | 0.683 |
| SVM (RBF, calibrated) | 70.1 % | 58.0 % | 0.807 | 0.688 |
| **Soft-voting ensemble (selected)** | 69.6 % | 63.2 % | 0.783 | 0.702 |

Hold-out (79 students): accuracy 67.1 %, ROC-AUC 0.599.
Most important features: goout, sex, age, schoolsup.

### Discussion
- With grades the models beat the baseline by about 25 percentage points; G2 and G1 dominate.
- Without grades the models are only slightly better than guessing (ROC-AUC about 0.70), which
  matches the difficulty of early prediction. The result is useful for ranking who may need
  attention, not for deciding.
- Plain accuracy would be misleading here, which is why ROC-AUC and balanced accuracy are used.
- The hold-out set is small (79 students); cross-validation is the more reliable estimate.

## 8. Web application
Predict (with examples, risk level, advice, what-if), Batch CSV, Data explorer, Model performance
and About. The project ships with the dataset and trained models and starts with `python run.py`.

## 9. Limitations
- Small dataset from two Portuguese schools.
- Students with G3 = 0 (mostly dropouts) are kept.
- Sensitive attributes (sex, age, address, family background) may introduce bias.
- What-if results show associations, not causes.

## 10. Future work
SHAP explanations, fairness analysis, combining the Portuguese-language dataset, regression on
the exact grade, a larger multi-school dataset, online deployment.

## 11. Conclusion
A model compared fairly against a baseline predicts pass/fail very well when earlier grades are
available and only moderately well without them. Packaging the data and trained models with a
one-click launcher makes the system easy to demonstrate.
