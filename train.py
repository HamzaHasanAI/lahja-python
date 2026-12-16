"""Train and evaluate Lahja on unseen message groups."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from feedback import APPROVED, read_rows

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "messages_improved.csv"
MODEL_FILE = ROOT / "lahja_model.joblib"


def main():
    data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    required = {"message", "label", "group_id"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {required - set(data.columns)}")
    data = data.dropna(subset=list(required)).drop_duplicates(subset=["message", "label"])
    if (data.groupby("group_id")["label"].nunique() > 1).any():
        raise ValueError("A group_id contains multiple labels")
    if data["label"].nunique() < 2:
        raise ValueError("At least two classes are required")

    X = data["message"].astype(str)
    y = data["label"].astype(str)
    groups = data["group_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
        raise AssertionError("A message group leaked into the test set")
    if set(y.iloc[train_idx]) != set(y):
        raise ValueError("Training split is missing a class")

    def new_model():
        return make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )

    model = new_model()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    predicted = model.predict(X.iloc[test_idx])
    labels = sorted(y.unique())

    print("Original message groups:", groups.nunique())
    print("Training groups:", groups.iloc[train_idx].nunique())
    print("Test groups:", groups.iloc[test_idx].nunique())
    print("Test examples:", len(test_idx))
    print(f"Accuracy: {accuracy_score(y.iloc[test_idx], predicted):.3f}")
    print(classification_report(y.iloc[test_idx], predicted, labels=labels, zero_division=0))
    print("Confusion matrix, rows = actual, columns = predicted")
    print(pd.DataFrame(confusion_matrix(y.iloc[test_idx], predicted, labels=labels),
                       index=labels, columns=labels))

    errors = pd.DataFrame({
        "message": X.iloc[test_idx].to_numpy(),
        "actual": y.iloc[test_idx].to_numpy(),
        "predicted": predicted,
        "group_id": groups.iloc[test_idx].to_numpy(),
    })
    errors = errors[errors.actual != errors.predicted].drop_duplicates("group_id")
    print("Representative errors:")
    print(errors.to_string(index=False))

    # Keep the original held-out evaluation fixed. Reviewed examples only enter
    # the final model; this metric does not measure any new class.
    final_X, final_y = X, y
    approved_rows = read_rows(APPROVED)
    if approved_rows:
        approved = pd.DataFrame(approved_rows, columns=["message", "label"])
        approved = approved.dropna().astype(str)
        approved["message"] = approved["message"].str.strip()
        approved["label"] = approved["label"].str.strip()
        approved = approved[(approved.message != "") & (approved.label != "")]
        if (approved.groupby("message")["label"].nunique() > 1).any():
            raise ValueError("An approved message has conflicting labels")
        approved = approved.drop_duplicates("message")
        approved = approved[~approved.message.isin(X)]
        new_labels = set(approved.label) - set(y)
        ready = {label for label in new_labels
                 if (approved.label == label).sum() >= 8}
        waiting = new_labels - ready
        if waiting:
            print("New classes waiting for 8 distinct approved messages:",
                  {label: int((approved.label == label).sum()) for label in sorted(waiting)})
        approved = approved[~approved.label.isin(waiting)]
        if not approved.empty:
            final_X = pd.concat([X, approved.message], ignore_index=True)
            final_y = pd.concat([y, approved.label], ignore_index=True)
            print("Approved examples used in final model:", len(approved))
            print("Final model classes:", sorted(final_y.unique()))

    # Evaluate first, then fit a separate deployable model on all usable data.
    final_model = new_model()
    final_model.fit(final_X, final_y)
    joblib.dump(final_model, MODEL_FILE)
    print(f"Saved model to {MODEL_FILE}")


if __name__ == "__main__":
    main()

