import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# 1. LOAD & CLEAN DATASET
df = pd.read_csv("credit_risk_dataset.csv")
print(f"Raw dataset shape: {df.shape}")

# Handle missing values using median imputation (documented in Methodology)
df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())
df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())

# Remove extreme age/employment outliers (e.g., age > 100 or emp_length > 60)
df = df[(df["person_age"] <= 100) & (df["person_emp_length"] <= 60)].copy()
print(f"Cleaned dataset shape: {df.shape}")
print("Class distribution (0 = Safe, 1 = Default):")
print(df["loan_status"].value_counts(normalize=True).round(4) * 100)
print("-" * 60)

y_true = df["loan_status"].values

# ALGORITHM 1: CRISP DETERMINISTIC VETO EXPERT SYSTEM (BASELINE)
def crisp_veto_system(row):
    # Rule 1: Historical Default & High-Risk Loan Grade Veto
    if row["cb_person_default_on_file"] == "Y" and row["loan_grade"] in ["D", "E", "F", "G"]:
        return 1
    # Rule 2: Excessive Debt-to-Income Burden Veto (>35% of annual income)
    if row["loan_percent_income"] > 0.35:
        return 1
    # Rule 3: Unstable Employment + Renting + High Interest Rate Veto
    if (
        row["person_emp_length"] < 1.0
        and row["person_home_ownership"] == "RENT"
        and row["loan_int_rate"] > 14.0
    ):
        return 1
    # Rule 4: Subprime Grade + High Interest Rate Veto
    if row["loan_grade"] in ["E", "F", "G"] and row["loan_int_rate"] > 15.0:
        return 1
    # Default Rule: Approve / Low Risk
    return 0

# ALGORITHM 2: MAMDANI-STYLE FUZZY RULE-BASED SYSTEM (FRBS)
def trimf(x, a, b, c):
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)


def trapmf(x, a, b, c, d):
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    elif b <= x <= c:
        return 1.0
    elif a < x < b:
        return (x - a) / (b - a)
    else:
        return (d - x) / (d - c)


def fuzzy_risk_score(row):
    debt = row["loan_percent_income"]
    rate = row["loan_int_rate"]
    emp = row["person_emp_length"]
    grade = row["loan_grade"]
    default_hist = 1.0 if row["cb_person_default_on_file"] == "Y" else 0.0
    is_renter = 1.0 if row["person_home_ownership"] == "RENT" else 0.0

    # 1. Fuzzification
    debt_low = trapmf(debt, -0.1, 0.0, 0.15, 0.25)
    debt_med = trimf(debt, 0.15, 0.28, 0.40)
    debt_high = trapmf(debt, 0.30, 0.40, 1.0, 1.1)

    rate_low = trapmf(rate, 0.0, 5.0, 9.5, 11.5)
    rate_med = trimf(rate, 10.0, 13.0, 16.0)
    rate_high = trapmf(rate, 14.0, 16.5, 25.0, 26.0)

    emp_unstable = trapmf(emp, -1.0, 0.0, 1.0, 3.0)
    emp_stable = trapmf(emp, 2.0, 4.0, 60.0, 61.0)

    grade_high_risk = 1.0 if grade in ["D", "E", "F", "G"] else (0.5 if grade == "C" else 0.0)

    # 2. Fuzzy Inference Rules (min = Fuzzy AND, max = Fuzzy OR)
    # High Risk Rules (consequent weight z = 0.90)
    r1 = min(debt_high, max(rate_med, rate_high))
    r2 = min(max(debt_med, debt_high), grade_high_risk)
    r3 = min(default_hist, max(rate_med, rate_high))
    r4 = min(emp_unstable, is_renter, debt_med)

    # Moderate Risk Rules (consequent weight z = 0.55)
    r5 = min(debt_med, rate_med)
    r6 = min(emp_unstable, grade_high_risk)

    # Low Risk Rules (consequent weight z = 0.10)
    r7 = min(debt_low, rate_low)
    r8 = min(debt_low, emp_stable, 1.0 - default_hist)
    r9 = min(debt_med, rate_low, 1.0 - default_hist)

    # 3. Weighted Average Defuzzification
    rules = [
        (r1, 0.95),
        (r2, 0.90),
        (r3, 0.85),
        (r4, 0.75),
        (r5, 0.55),
        (r6, 0.60),
        (r7, 0.10),
        (r8, 0.10),
        (r9, 0.20),
    ]

    numerator = sum(w * z for w, z in rules)
    denominator = sum(w for w, _ in rules)

    if denominator == 0:
        return 0.5  # Fallback neutral uncertainty score
    return numerator / denominator


# Run predictions
y_pred_alg1 = df.apply(crisp_veto_system, axis=1).values
y_scores_alg2 = df.apply(fuzzy_risk_score, axis=1).values
THRESHOLD = 0.52
y_pred_alg2 = (y_scores_alg2 >= THRESHOLD).astype(int)


# EVALUATION & REPORTING
def evaluate(name, y_true, y_pred, y_prob=None):
    print(f"\n=== {name} ===")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score : {f1_score(y_true, y_pred):.4f}")
    if y_prob is not None:
        print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix [TN, FP / FN, TP]:")
    print(cm)


evaluate("Algorithm 1: Crisp Veto Expert System", y_true, y_pred_alg1)
evaluate(f"Algorithm 2: Fuzzy Rule-Based System (Threshold={THRESHOLD})", y_true, y_pred_alg2, y_scores_alg2)