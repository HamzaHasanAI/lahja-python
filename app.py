"""Arabic interface for classifying and reviewing customer messages."""
from pathlib import Path
import subprocess
import sys

import joblib
import streamlit as st

from feedback import APPROVED, PENDING, read_rows, review, suggest

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "lahja_model.joblib"
LABELS = {
    "Account": "الحساب", "Delivery": "متابعة التوصيل", "Payment": "الدفع",
    "Product": "المنتجات", "Returns": "الإرجاع والتبديل",
    "Shipping": "معلومات الشحن",
}
EXAMPLES = ["وين وصلت شحنتي؟", "مش قادر أدخل على حسابي", "بدي اشتري كنب"]

st.set_page_config(page_title="لهجة | Lahja", page_icon="💬", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
  .stApp { direction: rtl; }
  .block-container { max-width: 1180px; padding-top: 2.5rem; padding-bottom: 4rem; }
  h1, h2, h3, p, label, .stCaption { text-align: right; }
  div[data-testid="stTextArea"] textarea { direction: rtl; text-align: right; min-height: 170px; }
  div[data-testid="stButton"] button { min-height: 2.75rem; }
  div[data-testid="stTabs"] [role="tablist"] { gap: .5rem; }
  .lahja-kicker { color: #69D8BF; font-size: .82rem; font-weight: 700; letter-spacing: .08em; }
  .lahja-hero { margin: .35rem 0 .3rem; font-size: clamp(2.2rem, 5vw, 3.4rem); font-weight: 800; line-height: 1.2; }
  .lahja-subtitle { color: #AAB9C9; font-size: 1.05rem; margin-bottom: 1.75rem; }
  .lahja-section { color: #D5E0EB; font-size: .9rem; font-weight: 700; margin: .5rem 0 1rem; }
  @media (max-width: 640px) { .block-container { padding: 1.25rem .9rem 3rem; } }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="lahja-kicker">LAHJA / لهجة</div>', unsafe_allow_html=True)
st.markdown('<div class="lahja-hero">افهم رسالة العميل بسرعة</div>', unsafe_allow_html=True)
st.markdown('<div class="lahja-subtitle">صنّف الرسائل العربية، راجع النتائج، وعلّم النموذج من أمثلة تعتمدها بنفسك.</div>',
            unsafe_allow_html=True)

if not MODEL_FILE.exists():
    st.error("ملف النموذج غير موجود. شغّل train.py مرة واحدة، ثم افتح التطبيق مجددًا.")
    st.stop()


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


model = load_model(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)
classify_tab, review_tab, about_tab = st.tabs(["تصنيف رسالة", "مراجعة الأمثلة", "عن النموذج"])

with classify_tab:
    input_column, result_column = st.columns([1.05, 1], gap="large")
    with input_column:
        st.markdown('<div class="lahja-section">01 / اكتب الرسالة</div>', unsafe_allow_html=True)
        st.write("جرّب رسالة من عندك أو اختَر مثالًا:")
        example_columns = st.columns(3, gap="small")
        for column, example in zip(example_columns, EXAMPLES):
            if column.button(example, key=f"example_{example}", use_container_width=True):
                st.session_state["message_input"] = example
                st.session_state["classified_message"] = None
                st.rerun()
        message = st.text_area("رسالة العميل", key="message_input",
                               placeholder="مثال: انخصم المبلغ مرتين وما تأكد الطلب")
        if st.button("صنّف الرسالة", type="primary", use_container_width=True):
            if not message.strip():
                st.warning("اكتب رسالة قبل التصنيف.")
            else:
                st.session_state["classified_message"] = message.strip()

    with result_column:
        st.markdown('<div class="lahja-section">02 / النتيجة</div>', unsafe_allow_html=True)
        if message.strip() and st.session_state.get("classified_message") == message.strip():
            probabilities = model.predict_proba([message.strip()])[0]
            ranked = sorted(zip(model.classes_, probabilities),
                            key=lambda item: item[1], reverse=True)
            label, score = ranked[0]
            if score < 0.5:
                st.warning("النتيجة غير حاسمة. قد تكون الرسالة خارج الفئات الحالية؛ راجعها يدويًا.")
            else:
                st.success(f"الفئة الأقرب: {LABELS.get(label, label)}")
            st.caption(f"أعلى درجة من النموذج: {score:.1%} — هذه ليست نسبة ثقة مضمونة.")
            st.markdown("**درجات الفئات**")
            for category, probability in ranked:
                name_column, score_column = st.columns([3, 1])
                name_column.write(LABELS.get(category, category))
                score_column.write(f"{probability:.1%}")
                st.progress(float(probability))

            with st.container(border=True):
                st.markdown("**النتيجة مش صحيحة؟**")
                st.caption("احفظ اقتراحك، وبعدها راجعه في تبويب «مراجعة الأمثلة».")
                choice = st.selectbox("الفئة الصحيحة", [*model.classes_, "فئة جديدة…"],
                                      format_func=lambda value: LABELS.get(value, value))
                correct_label = (st.text_input("اسم الفئة الجديدة، مثل: شراء")
                                 if choice == "فئة جديدة…" else choice)
                if st.button("احفظ الاقتراح", use_container_width=True):
                    try:
                        suggest(message, correct_label)
                    except ValueError as error:
                        st.error(str(error))
                    else:
                        st.success("حُفظ الاقتراح للمراجعة. النموذج ما تعلّم منه بعد.")
        else:
            with st.container(border=True):
                st.markdown("**النتيجة رح تظهر هون**")
                st.write("اكتب رسالة واضغط «صنّف الرسالة» حتى تشوف الفئة الأقرب ودرجات الفئات الأخرى.")

with review_tab:
    pending = read_rows(PENDING)
    approved = read_rows(APPROVED)
    st.subheader("راجع الأمثلة قبل التدريب")
    st.caption("الرسائل اللي تحفظها بتبقى على جهازك، وما بتدخل التدريب إلا بعد اعتمادك إلها.")
    count_a, count_b = st.columns(2)
    count_a.metric("بانتظار المراجعة", len(pending))
    count_b.metric("أمثلة معتمدة", len(approved))
    if pending:
        by_id = {row["id"]: row for row in pending}
        selected = st.selectbox("اختر اقتراحًا لمراجعته", list(by_id),
                                format_func=lambda key: by_id[key]["message"])
        with st.container(border=True):
            st.markdown("**الرسالة**")
            st.write(by_id[selected]["message"])
            st.markdown(f"**الفئة المقترحة:** {by_id[selected]['label']}")
            approve_column, discard_column = st.columns(2)
            if approve_column.button("اعتمد المثال", type="primary", use_container_width=True):
                review(selected, approve=True)
                st.rerun()
            if discard_column.button("احذف الاقتراح", use_container_width=True):
                review(selected, approve=False)
                st.rerun()
    else:
        st.info("ما في اقتراحات بانتظار المراجعة. صنّف رسالة واحفظ تصحيحًا حتى يظهر هون.")
    st.divider()
    st.subheader("تدريب النموذج")
    if approved:
        counts = {}
        for row in approved:
            counts[row["label"]] = counts.get(row["label"], 0) + 1
        st.write("الأمثلة المعتمدة حسب الفئة:", counts)
        st.caption("الفئة الجديدة تحتاج 8 رسائل مختلفة على الأقل. تقييم 79.7% لا يقيسها.")
        if st.button("أعد التدريب بالأمثلة المعتمدة", type="primary"):
            with st.spinner("جاري التدريب…"):
                result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "train.py")],
                                        cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                st.error(result.stderr or "فشل التدريب")
            else:
                st.session_state["training_report"] = result.stdout
                st.success("انتهى التدريب. حدّث الصفحة لتجربة النموذج الجديد.")
    else:
        st.info("اعتمد مثالًا واحدًا على الأقل حتى تقدر تعيد التدريب.")
    if st.session_state.get("training_report"):
        with st.expander("تفاصيل التدريب"):
            st.code(st.session_state["training_report"])

with about_tab:
    st.subheader("كيف يشتغل لهجة؟")
    st.write("النموذج يحوّل الرسالة إلى سمات نصية باستخدام TF-IDF، ثم تختار خوارزمية Logistic Regression الفئة الأقرب.")
    st.write("الفئات الأصلية: الحساب، متابعة التوصيل، الدفع، المنتجات، الإرجاع والتبديل، ومعلومات الشحن.")
    metric_a, metric_b = st.columns(2)
    metric_a.metric("اختبار المجموعات الأصلية", "79.7%")
    metric_b.metric("مجموعة تجربة إضافية", "22 / 24")
    st.caption("النتيجتان على بيانات اصطناعية. قياس 79.7% للفئات الست الأصلية، ولا يشمل أي فئة تضيفها لاحقًا.")
    st.info("إذا كانت الرسالة خارج الفئات الحالية، النموذج قد يختار فئة قريبة حتى لو كانت غلط. راجع الرسائل غير الواضحة يدويًا.")
