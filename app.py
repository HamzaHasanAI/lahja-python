"""Small Streamlit interface for the trained Arabic intent classifier."""
from pathlib import Path
import subprocess
import sys

import joblib
import streamlit as st

from feedback import APPROVED, PENDING, read_rows, review, suggest

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "lahja_model.joblib"
LABELS = {
    "Account": "الحساب",
    "Delivery": "متابعة التوصيل",
    "Payment": "الدفع",
    "Product": "المنتجات",
    "Returns": "الإرجاع والتبديل",
    "Shipping": "معلومات الشحن",
}

st.set_page_config(page_title="لهجة | Lahja", page_icon="💬")
st.title("لهجة | Lahja")
st.write("تجربة تعليمية لتصنيف رسائل خدمة العملاء بالعربي")
st.caption("الرسائل التي تحفظها للمراجعة تبقى على جهازك، ولا تُضاف للتدريب إلا بعد اعتمادك لها.")

if not MODEL_FILE.exists():
    st.error("شغّل train.py أولًا لإنشاء ملف النموذج.")
    st.stop()


@st.cache_resource
def load_model(path, modified_time):
    # modified_time makes Streamlit reload the model after retraining.
    return joblib.load(path)


model = load_model(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)
message = st.text_area("اكتب رسالة العميل", placeholder="مثلاً: وين وصلت الشحنة؟")

if st.button("صنّف الرسالة"):
    if not message.strip():
        st.warning("اكتب رسالة أولًا.")
    else:
        st.session_state["classified_message"] = message.strip()

if message.strip() and st.session_state.get("classified_message") == message.strip():
    probabilities = model.predict_proba([message.strip()])[0]
    ranked = sorted(zip(model.classes_, probabilities),
                    key=lambda item: item[1], reverse=True)
    label, score = ranked[0]
    if score < 0.5:
        st.warning("ما قدرت أحدد فئة مناسبة بثقة. الرسالة قد تكون خارج الفئات المتاحة؛ راجعها يدويًا.")
    else:
        st.success(f"الفئة المتوقعة: {LABELS.get(label, label)}")
    for category, probability in ranked:
        st.progress(float(probability),
                    text=f"{LABELS.get(category, category)} — {probability:.1%}")
    st.caption("الدرجات تقديرية وليست نسب ثقة مؤكدة. حد 50% للتنبيه فقط، وقد يخطئ النموذج حتى فوقه.")

    with st.expander("التصنيف غلط؟ اقترح الفئة الصحيحة"):
        choice = st.selectbox("الفئة الصحيحة", [*model.classes_, "فئة جديدة…"],
                              format_func=lambda value: LABELS.get(value, value))
        correct_label = (st.text_input("اسم الفئة الجديدة، مثل: شراء")
                         if choice == "فئة جديدة…" else choice)
        if st.button("احفظ للمراجعة"):
            try:
                suggest(message, correct_label)
            except ValueError as error:
                st.error(str(error))
            else:
                st.success("حُفظت الرسالة للمراجعة فقط. النموذج لم يتعلم منها بعد.")

with st.expander("مراجعة الرسائل المحفوظة والتدريب"):
    pending = read_rows(PENDING)
    approved = read_rows(APPROVED)
    st.write(f"بانتظار المراجعة: {len(pending)} | معتمدة: {len(approved)}")
    if pending:
        by_id = {row["id"]: row for row in pending}
        selected = st.selectbox("اختر رسالة", list(by_id),
                                format_func=lambda key: f"{by_id[key]['message']} ← {by_id[key]['label']}")
        st.write(f"الرسالة: {by_id[selected]['message']}")
        st.write(f"الفئة المقترحة: {by_id[selected]['label']}")
        left, right = st.columns(2)
        if left.button("اعتمد المثال"):
            review(selected, approve=True)
            st.rerun()
        if right.button("احذف الاقتراح"):
            review(selected, approve=False)
            st.rerun()
    if approved:
        counts = {}
        for row in approved:
            counts[row["label"]] = counts.get(row["label"], 0) + 1
        st.write("الأمثلة المعتمدة حسب الفئة:", counts)
        st.caption("الفئة الجديدة تحتاج 8 رسائل مختلفة على الأقل. التقييم الأصلي لا يقيس أداء الفئات الجديدة.")
        if st.button("أعد تدريب النموذج بالأمثلة المعتمدة"):
            with st.spinner("جاري التدريب…"):
                result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "train.py")],
                                        cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                st.error(result.stderr or "فشل التدريب")
            else:
                st.session_state["training_report"] = result.stdout
                st.success("انتهى التدريب. حدّث الصفحة لتجربة النموذج الجديد.")
    if st.session_state.get("training_report"):
        st.code(st.session_state["training_report"])
