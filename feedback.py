"""Keep user examples local until they are reviewed and approved."""
import csv
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
PENDING = ROOT / "pending_examples.csv"
APPROVED = ROOT / "approved_examples.csv"


def read_rows(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def suggest(message, label):
    message, label = message.strip(), label.strip()
    if not message or not label:
        raise ValueError("اكتب الرسالة واسم الفئة.")
    if len(label) > 40:
        raise ValueError("اسم الفئة طويل جدًا.")
    pending = read_rows(PENDING)
    approved = read_rows(APPROVED)
    if any(row["message"] == message for row in pending + approved):
        raise ValueError("هذه الرسالة محفوظة للمراجعة من قبل.")
    pending.append({"id": uuid4().hex, "message": message, "label": label})
    write_rows(PENDING, pending, ["id", "message", "label"])


def review(example_id, approve):
    pending = read_rows(PENDING)
    match = next((row for row in pending if row["id"] == example_id), None)
    if match is None:
        raise ValueError("الرسالة لم تعد موجودة في قائمة المراجعة.")
    if approve:
        approved = read_rows(APPROVED)
        approved.append({"message": match["message"], "label": match["label"]})
        write_rows(APPROVED, approved, ["message", "label"])
    write_rows(PENDING, [row for row in pending if row["id"] != example_id],
               ["id", "message", "label"])
