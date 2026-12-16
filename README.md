# Lahja Python | لهجة

An educational Arabic customer-support intent classifier. It routes a message to one of six categories using TF-IDF and logistic regression. The [dataset](messages_improved.csv) contains fictional examples written for this project.

| Intent | Example |
| --- | --- |
| Account | نسيت كلمة السر |
| Delivery | وين وصلت الشحنة؟ |
| Payment | كود الخصم ما بشتغل |
| Product | هل الساعة ضد الماء؟ |
| Returns | المنتج مكسور وبدي أرجعه |
| Shipping | كم تكلفة الشحن؟ |

## Run it

Use Python 3.12 or later. From the repository folder:

```sh
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py
.venv\Scripts\python -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` in the last three commands. The training command evaluates the model and writes `lahja_model.joblib`. The model file is generated locally and is excluded from Git.

### Add a category through review

1. In the app, classify a message. Open **"التصنيف غلط؟ اقترح الفئة الصحيحة"** and choose an existing class or enter a new class name, such as `شراء`.
2. Save the suggestion. It goes to a local `pending_examples.csv`; the model does not learn it yet.
3. Open **"مراجعة الرسائل المحفوظة والتدريب"**. Read each message and its suggested class, then approve or discard it. Approved messages go to a local `approved_examples.csv`.
4. Collect at least **8 distinct approved messages** for each new class, preferably with different wording and products. Click **"أعد تدريب النموذج بالأمثلة المعتمدة"**, then refresh the app. The next model includes the new class.

Both feedback CSV files and the generated model stay on your computer and are ignored by Git. An eight-example class is only a starting point; it may still perform poorly. The training report's 79.7% held-out score evaluates the original six classes only and does **not** measure a newly added class. Keep separate examples for a new-class test before claiming an accuracy for it.

## How it works

The CSV has `message`, `label`, and `group_id` columns. Each original message has eight closely related phrasings that share a `group_id`. There are 928 rows from 116 original messages, across six intents. [train.py](train.py) removes missing and duplicate rows, then uses `GroupShuffleSplit` so variants of the same original message cannot appear on both sides of the train/test split.

`TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)` converts each message to numeric features. `LogisticRegression(class_weight="balanced")` learns to predict its intent. The final model is fitted on all available data after evaluation and loaded by [app.py](app.py).

## Evaluation

With `random_state=42`, the current version scored **79.7% accuracy on 192 test rows from 24 held-out original messages**. Macro F1 was **0.80**. Group-based 5-fold validation averaged **78.2% accuracy**. These are measurements on synthetic data, not an estimate of production accuracy.

### Problems we found and how we addressed them

1. **Broken input data.** Missing commas in early Python lists concatenated adjacent strings, and unequal list lengths prevented a DataFrame from being created. We corrected the pairs and added checks for missing values and duplicate rows.
2. **Misleading test design.** Eight phrasings of one message are not eight independent examples. We added `group_id` and split on groups so related phrasings stay together.
3. **Low baseline accuracy.** The first Python model reached **45.8%** on its held-out test. We switched character analysis to `char_wb`, expanded n-grams from 2–4 to 2–5 characters, used sublinear term frequency, and balanced class weights. On the same original split it reached **66.7%**. Because these settings changed together, the gain cannot be attributed to a single one.
4. **Product and Returns were missed.** On that split, recall for both was **0**. Inspection showed examples such as “القطعة مقاومة للماء؟” predicted as Returns and “وصلني منتج مكسور” predicted as Delivery. We wrote 44 additional original messages about product properties, returns, and payment, then generated related phrasings. Across five group-based folds, mean accuracy rose from **62.5% to 78.2%**. On the current split, Product recall is **32/32** and Returns recall is **32/48**.
5. **The first practice UI did not use the model.** Its model load was under the empty-input branch and referenced a missing path. The published Streamlit app now loads the saved model from the repository folder and shows the six output scores.
6. **An unsupported purchase request looked like a valid Returns prediction.** For "بدي أشتري كنب", the highest score was 46.7% for Returns even though purchase is not one of the six classes. The app now shows a manual-review warning instead of a success label when the top score is below 50%. This heuristic does not reliably detect every out-of-scope message because the model's scores are not calibrated.
7. **One message cannot define a new class.** We added an explicit suggestion and approval workflow. Only reviewed examples enter the next final model, and a new class waits for eight distinct examples. Its quality still needs a separate test.

## Limits and next work

### Extra challenge set

We also wrote 24 new fictional messages, four per class, in [challenge_cases.csv](challenge_cases.csv). They are kept out of training. Run `python evaluate_challenge.py` after `python train.py` to check the saved model. It got **22/24 (91.7%)** correct on this small set. The two errors crossed Account and Payment: a failed order with a card charge was predicted Account, and a missing login code was predicted Payment. This is an exploratory check written by the project authors, not a real-customer or blinded benchmark. It does not replace the 79.7% held-out evaluation above. Future training changes should leave this set untouched or use a new independent set for final evaluation.

The six classes overlap. For example, a refund question may mention payment, and a delivery question may mention a product. The model still misses some Account, Delivery, and Returns examples. Scores are uncalibrated. A 100% score on this small synthetic set would not prove the model works on real customer messages.

The next step is to collect or annotate a larger, genuinely diverse dataset with permission, keep an independent test set, and review misclassified messages. Avoid adding test examples to training and then reporting the old test score.
