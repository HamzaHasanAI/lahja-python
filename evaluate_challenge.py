"""Evaluate the saved model on manually written messages outside training data."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
cases = pd.read_csv(ROOT / "challenge_cases.csv", encoding="utf-8-sig")
training = pd.read_csv(ROOT / "messages_improved.csv", encoding="utf-8-sig")
overlap = set(cases["message"]) & set(training["message"])
if overlap:
    raise ValueError(f"Challenge messages already in training: {overlap}")

model = joblib.load(ROOT / "lahja_model.joblib")
cases["predicted"] = model.predict(cases["message"])
cases["top_score"] = model.predict_proba(cases["message"]).max(axis=1).round(3)
print(f"Accuracy: {accuracy_score(cases['label'], cases['predicted']):.3f}")
print(classification_report(cases["label"], cases["predicted"], zero_division=0))
print("Errors:")
print(cases[cases["label"] != cases["predicted"]].to_string(index=False))
