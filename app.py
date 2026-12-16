"""Small Streamlit interface for the trained Arabic intent classifier."""
from pathlib import Path

import joblib
import streamlit as st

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
        probabilities = model.predict_proba([message.strip()])[0]
        ranked = sorted(
            zip(model.classes_, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
        label, score = ranked[0]
        if score < 0.5:
            st.warning("ما قدرت أحدد فئة مناسبة بثقة. الرسالة قد تكون خارج الفئات المتاحة؛ راجعها يدويًا.")
        else:
            st.success(f"الفئة المتوقعة: {LABELS.get(label, label)}")
        for category, probability in ranked:
            st.progress(float(probability),
                        text=f"{LABELS.get(category, category)} — {probability:.1%}")
        st.caption("الدرجات تقديرية وليست نسب ثقة مؤكدة. حد 50% للتنبيه فقط، وقد يخطئ النموذج حتى فوقه.")
