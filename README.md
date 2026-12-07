```python
import cv2
import matplotlib.pyplot as plt

img = cv2.imread('image_ad76fc.png')
h, w, _ = img.shape
print(f"Image dimensions: {w}x{h}")

# Crop the file list area to read filenames and details clearly
crop_files = img[int(h*0.1):h, 0:w]
cv2.imwrite('crop_files.png', crop_files)

# Crop the header area
crop_header = img[0:int(h*0.18), 0:w]
cv2.imwrite('crop_header.png', crop_header)


```

```text
Traceback (most recent call last):
  File "<xbox-string>", line 5, in <module>
    h, w, _ = img.shape
AttributeError: 'NoneType' object has no attribute 'shape'


```

```python
import os
print("Files in cwd:", os.listdir('.'))


```

```text
Files in cwd: ['input_file_0.png', 'validate.py', 'tfidf_vectorizer.pkl', 'svm_model.pkl', 'phishing_detection_combined.ipynb', 'CEAS_08.csv', 'app.py', 'Marwan_Eltahan_CV.docx']


```

```python
import cv2

img = cv2.imread('input_file_0.png')
h, w, _ = img.shape
print("Image size:", w, h)

# Save zoomed crops of top and bottom rows
cv2.imwrite('crop_top.png', img[0:int(h*0.55), 0:w])
cv2.imwrite('crop_bottom.png', img[int(h*0.45):h, 0:w])

# Inspect validate.py and app.py to see what files they reference
for fname in ['validate.py', 'app.py']:
    try:
        with open(fname, 'r', encoding='utf-8', errors='replace') as f:
            print(f"=== {fname} (first 60 lines) ===")
            for i in range(60):
                line = f.readline()
                if not line:
                    break
                print(line.rstrip())
    except Exception as e:
        print(fname, e)


```

```text
Image size: 899 356
=== validate.py (first 60 lines) ===
import pandas as pd
import joblib
import numpy as np

print("Loading model and vectorizer...")
model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("Loading CEAS_08 dataset for validation...")
df = pd.read_csv("CEAS_08.csv")

# Adjust column names based on your dataset structure
# Typically: 'body' or 'text' for content, 'label' for class (1 = phish, 0 = legit)
text_col = 'body' if 'body' in df.columns else df.columns[0]
label_col = 'label' if 'label' in df.columns else df.columns[-1]

# Sample 20 random emails (10 phishing, 10 legitimate if balanced)
sample_df = df.sample(n=20, random_state=42)

print("\nRunning spot-check validation on 20 random samples...")
print("-" * 65)
print(f"{'Actual':<10} | {'Predicted':<10} | {'Confidence':<12} | {'Status'}")
print("-" * 65)

correct = 0
for idx, row in sample_df.iterrows():
    text = str(row[text_col])
    actual = int(row[label_col])

    # Vectorise and predict
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    # Get confidence score using decision function
    try:
        dec = model.decision_function(vec)[0]
        conf = 1 / (1 + np.exp(-dec))
        if pred == 0:
            conf = 1 - conf
    except Exception:
        conf = 0.95  # Fallback if decision_function is unavailable

    conf_pct = f"{conf * 100:.1f}%"

    actual_str = "Phish" if actual == 1 else "Legit"
    pred_str = "Phish" if pred == 1 else "Legit"

    status = "✓ Pass" if actual == pred else "✗ Fail"
    if actual == pred:
        correct += 1

    print(f"{actual_str:<10} | {pred_str:<10} | {conf_pct:<12} | {status}")

print("-" * 65)
print(f"Validation Accuracy: {correct}/20 ({(correct/20)*100:.1f}%)")
=== app.py (first 60 lines) ===
import streamlit as st
import joblib
import numpy as np
import re
from pathlib import Path

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #0d0d0d !important;
    color: #f0f0f0 !important;
}
.stApp { background-color: #0d0d0d !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; max-width: 760px !important; }

/* Header */
.pg-header { text-align: center; padding: 1.5rem 0 1rem 0; }
.pg-logo { font-size: 3rem; margin-bottom: 0.3rem; }
.pg-title { font-size: 2.6rem; font-weight: 900; letter-spacing: -0.04em; color: #ffffff; margin: 0; }
.pg-title span { color: #6c63ff; }
.pg-sub { font-size: 0.78rem; color: #555; letter-spacing: 0.15em; text-transform: uppercase; margin-top: 0.4rem; }
.pg-divider { height: 1px; background: #1e1e1e; margin: 1.2rem 0; }

/* Stats bar */
.stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.8rem; margin-bottom: 1.2rem; }
.stat-box { background: #111; border: 1px solid #1e1e1e; border-radius: 12px; padding: 0.9rem; text-align: center; }
.stat-val { font-size: 1.4rem; font-weight: 800; color: #6c63ff; line-height: 1.1; }
.stat-lbl { font-size: 0.62rem; color: #444; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.2rem; }

/* Input card */
.input-card { background: #111; border: 1px solid #1e1e1e; border-radius: 14px; padding: 1.4rem; margin-bottom: 1rem; }
.card-label { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.15em; text-transform: uppercase; color: #444; margin-bottom: 0.8rem; }

/* Streamlit input overrides */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #0d0d0d !important;
    border: 1px solid #222 !important;
    border-radius: 8px !important;
    color: #f0f0f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #6c63ff !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.2) !important;
}


```

```python
# Read requirements.txt if present
try:
    with open('requirements.txt', 'r', encoding='utf-8', errors='replace') as f:
        print("=== requirements.txt ===")
        print(f.read())
except Exception as e:
    print("requirements.txt:", e)

# Check what phishing_detection_combined.ipynb contains
import json
try:
    with open('phishing_detection_combined.ipynb', 'r', encoding='utf-8', errors='replace') as f:
        nb = json.load(f)
        print("=== phishing_detection_combined.ipynb cells count:", len(nb.get('cells', [])))
        for idx, c in enumerate(nb.get('cells', [])):
            src = "".join(c.get('source', []))
            if any(k in src.lower() for k in ['accuracy', 'f1', 'ceas', 'kaggle', 'joblib', '56,478', '56478', 'precision', 'recall', 'logistic']):
                print(f"--- Cell {idx} ({c.get('cell_type')}) ---")
                print(src[:800])
except Exception as e:
    print("ipynb:", e)


```

```text
requirements.txt: [Errno 2] No such file or directory: 'requirements.txt'
=== phishing_detection_combined.ipynb cells count: 33
--- Cell 0 (markdown) ---
# Phishing Email Detection — Combined Dataset Training
### CN6000 Final Year Project — BSc Computer Science

This notebook trains and evaluates SVM and Logistic Regression on a **combined dataset**
merging CEAS_08 (2008 benchmark) with a modern Kaggle phishing dataset (2023).

**Pipeline:**
1. Load and inspect both datasets
2. Standardise labels and columns
3. Merge and deduplicate
4. TF-IDF feature extraction
5. 80/20 train/test split
6. Train SVM and Logistic Regression
7. Evaluate both models
8. Compare before vs after results
9. Save best model
--- Cell 2 (code) ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    classification_report, confusion_matrix
)

print('All libraries imported successfully.')
--- Cell 3 (markdown) ---
## Step 2 — Upload Both Datasets

When the upload box appears, select **both files at once**:
- `CEAS_08.csv`
- `Phishing_Email.csv`
--- Cell 6 (code) ---
# Load CEAS_08
ceas = pd.read_csv('CEAS_08.csv')
print('CEAS_08 loaded:')
print(f'  Rows:    {len(ceas):,}')
print(f'  Columns: {ceas.columns.tolist()}')
print(f'  Labels:  {ceas["label"].value_counts().to_dict()}')
print()
--- Cell 7 (code) ---
# Load Kaggle dataset
kaggle = pd.read_csv('Phishing_Email.csv')
print('Kaggle Phishing Email dataset loaded:')
print(f'  Rows:    {len(kaggle):,}')
print(f'  Columns: {kaggle.columns.tolist()}')
print(f'  Labels:  {kaggle["Email Type"].value_counts().to_dict()}')
--- Cell 9 (code) ---
# ── Standardise CEAS_08 ──
ceas['subject'] = ceas['subject'].fillna('')
ceas['body']    = ceas['body'].fillna('')
ceas_std = pd.DataFrame({
    'text':   ceas['subject'] + ' ' + ceas['body'],
    'label':  ceas['label'],
    'source': 'CEAS_08'
})

print(f'CEAS_08 standardised: {len(ceas_std):,} rows')
print(f'  Phishing:   {(ceas_std["label"]==1).sum():,}')
print(f'  Legitimate: {(ceas_std["label"]==0).sum():,}')
--- Cell 10 (code) ---
# ── Standardise Kaggle dataset ──
# Drop nulls
kaggle = kaggle.dropna(subset=['Email Text'])

# Convert labels: 'Phishing Email' → 1, 'Safe Email' → 0
kaggle_std = pd.DataFrame({
    'text':   kaggle['Email Text'],
    'label':  kaggle['Email Type'].map({'Phishing Email': 1, 'Safe Email': 0}),
    'source': 'Kaggle'
})

print(f'Kaggle dataset standardised: {len(kaggle_std):,} rows')
print(f'  Phishing:   {(kaggle_std["label"]==1).sum():,}')
print(f'  Legitimate: {(kaggle_std["label"]==0).sum():,}')
--- Cell 12 (code) ---
# Combine both datasets
combined = pd.concat([ceas_std, kaggle_std], ignore_index=True)
print(f'Combined before deduplication: {len(combined):,} rows')

# Clean whitespace in text
combined['text'] = combined['text'].str.replace(r'\s+', ' ', regex=True).str.strip()

# Remove duplicate emails (same text regardless of source)
before = len(combined)
combined = combined.drop_duplicates(subset=['text'])
after = len(combined)
removed = before - after

print(f'Duplicates removed: {removed:,}')
print(f'Combined after deduplication: {len(combined):,} rows')
print()
print('Final label distribution:')
print(f'  Phishing:   {(combined["label"]==1).sum():,} ({(combined["label"]==1).sum()/len(combined)*100:.1f}%)')
print(f'  Legitimate: {(combined["label"]==0).sum():,} ({(combined["label"]==0).sum()/len(
--- Cell 13 (code) ---
# Visualise combined dataset distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Class distribution
combined['label'].value_counts().plot(
    kind='bar', ax=axes[0],
    color=['#2ecc71', '#e74c3c'],
    edgecolor='black'
)
axes[0].set_title('Combined Dataset — Class Distribution', fontweight='bold')
axes[0].set_xlabel('Label (0=Legitimate, 1=Phishing)')
axes[0].set_ylabel('Count')
axes[0].set_xticklabels(['Legitimate', 'Phishing'], rotation=0)

# Source breakdown
combined['source'].value_counts().plot(
    kind='bar', ax=axes[1],
    color=['#3498db', '#e67e22'],
    edgecolor='black'
)
axes[1].set_title('Combined Dataset — Source Breakdown', fontweight='bold')
axes[1].set_xlabel('Source')
axes[1].set_ylabel('Count')
axes[1].set_xticklabels(['CEAS_08', 'Kaggle'], rotation=0)

--- Cell 19 (code) ---
print('Training SVM...')
svm_model = LinearSVC(random_state=42, max_iter=1000)
svm_model.fit(X_train_tfidf, y_train)
svm_predictions = svm_model.predict(X_test_tfidf)

svm_accuracy  = accuracy_score(y_test, svm_predictions)
svm_precision = precision_score(y_test, svm_predictions)
svm_recall    = recall_score(y_test, svm_predictions)
svm_f1        = f1_score(y_test, svm_predictions)

print()
print('=' * 40)
print('        SVM RESULTS (COMBINED)')
print('=' * 40)
print(f'Accuracy:  {svm_accuracy:.4f}  ({svm_accuracy*100:.2f}%)')
print(f'Precision: {svm_precision:.4f}  ({svm_precision*100:.2f}%)')
print(f'Recall:    {svm_recall:.4f}  ({svm_recall*100:.2f}%)')
print(f'F1-Score:  {svm_f1:.4f}  ({svm_f1*100:.2f}%)')
print('=' * 40)
print()
print(classification_report(y_test, svm_predictions,
   
--- Cell 21 (markdown) ---
## Step 9 — Train and Evaluate Logistic Regression
--- Cell 22 (code) ---
print('Training Logistic Regression...')
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)
lr_predictions = lr_model.predict(X_test_tfidf)

lr_accuracy  = accuracy_score(y_test, lr_predictions)
lr_precision = precision_score(y_test, lr_predictions)
lr_recall    = recall_score(y_test, lr_predictions)
lr_f1        = f1_score(y_test, lr_predictions)

print()
print('=' * 40)
print('  LOGISTIC REGRESSION (COMBINED)')
print('=' * 40)
print(f'Accuracy:  {lr_accuracy:.4f}  ({lr_accuracy*100:.2f}%)')
print(f'Precision: {lr_precision:.4f}  ({lr_precision*100:.2f}%)')
print(f'Recall:    {lr_recall:.4f}  ({lr_recall*100:.2f}%)')
print(f'F1-Score:  {lr_f1:.4f}  ({lr_f1*100:.2f}%)')
print('=' * 40)
print()
print(classification_report(y_test, lr_prediction
--- Cell 23 (code) ---
# LR Confusion Matrix
lr_cm = confusion_matrix(y_test, lr_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    lr_cm, annot=True, fmt='d', cmap='Oranges',
    xticklabels=['Legitimate', 'Phishing'],
    yticklabels=['Legitimate', 'Phishing']
)
plt.title('Logistic Regression — Confusion Matrix (Combined)', fontsize=13, fontweight='bold')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('lr_confusion_matrix_combined.png', dpi=150)
plt.show()
--- Cell 25 (code) ---
results = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'SVM': [round(svm_accuracy,4), round(svm_precision,4),
            round(svm_recall,4),   round(svm_f1,4)],
    'Logistic Regression': [round(lr_accuracy,4), round(lr_precision,4),
                             round(lr_recall,4),   round(lr_f1,4)]
})
results['Winner'] = results.apply(
    lambda row: 'SVM' if row['SVM'] > row['Logistic Regression']
    else ('Logistic Regression' if row['Logistic Regression'] > row['SVM'] else 'Tie'),
    axis=1
)

print('=' * 60)
print('     MODEL COMPARISON — COMBINED DATASET')
print('=' * 60)
print(results.to_string(index=False))
print('=' * 60)
--- Cell 26 (markdown) ---
## Step 11 — Before vs After Comparison

These are the CEAS_08-only results from the original notebook.
We compare them against the combined dataset results.
--- Cell 27 (code) ---
# CEAS_08 only results (from original training notebook)
ceas_only = {
    'Accuracy':  0.9971,
    'Precision': 0.9970,
    'Recall':    0.9977,
    'F1-Score':  0.9974
}

# Combined dataset results
combined_results = {
    'Accuracy':  round(svm_accuracy, 4),
    'Precision': round(svm_precision, 4),
    'Recall':    round(svm_recall, 4),
    'F1-Score':  round(svm_f1, 4)
}

print('=' * 60)
print('     SVM — BEFORE vs AFTER COMPARISON')
print('=' * 60)
print(f'{"Metric":<15} {"CEAS_08 Only":>14} {"Combined":>12} {"Change":>10}')
print('-' * 60)
for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
    before = ceas_only[metric]
    after  = combined_results[metric]
    change = after - before
    arrow  = '▲' if change > 0 else ('▼' if change < 0 else '=')
    print(f'{metric:<1
--- Cell 28 (code) ---
# Before vs After bar chart
metrics   = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
before_scores = [ceas_only[m]        for m in metrics]
after_scores  = [combined_results[m] for m in metrics]

x     = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - width/2, before_scores, width,
               label='CEAS_08 Only', color='#95a5a6', edgecolor='black')
bars2 = ax.bar(x + width/2, after_scores,  width,
               label='Combined Dataset', color='#3498db', edgecolor='black')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8.5)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
       
--- Cell 30 (code) ---
joblib.dump(svm_model, 'svm_model.pkl')
joblib.dump(tfidf,     'tfidf_vectorizer.pkl')

print('Updated model saved:')
print('  svm_model.pkl        — trained on combined dataset')
print('  tfidf_vectorizer.pkl — fitted on combined dataset')
print()
print('Download and replace your existing model files.')

files.download('svm_model.pkl')
files.download('tfidf_vectorizer.pkl')
--- Cell 32 (code) ---
tn,  fp,  fn,  tp  = svm_cm.ravel()
tn2, fp2, fn2, tp2 = lr_cm.ravel()

print('=' * 60)
print('         DISSERTATION RESULTS SUMMARY')
print('         COMBINED DATASET')
print('=' * 60)
print(f'CEAS_08 emails:    {len(ceas_std):,}')
print(f'Kaggle emails:     {len(kaggle_std):,}')
print(f'After merging:     {len(combined):,} (duplicates removed: {removed:,})')
print(f'Phishing:          {(combined["label"]==1).sum():,} ({(combined["label"]==1).sum()/len(combined)*100:.1f}%)')
print(f'Legitimate:        {(combined["label"]==0).sum():,} ({(combined["label"]==0).sum()/len(combined)*100:.1f}%)')
print(f'Train/Test split:  80% / 20%')
print(f'Training set:      {len(X_train):,} emails')
print(f'Test set:          {len(X_test):,} emails')
print(f'Features:          TF-IDF (max 10,000 features, 1


```

```python
# Check imports and file references across app.py and phishing_detection_combined.ipynb
with open('app.py', 'r', encoding='utf-8', errors='replace') as f:
    app_txt = f.read()

import re
print("Imports in app.py:", [line for line in app_txt.splitlines() if line.startswith('import ') or line.startswith('from ')])
print("File / pickle / csv mentions in app.py:", re.findall(r'[\w.-]+\.(?:pkl|csv|txt|json|ipynb)', app_txt))

with open('phishing_detection_combined.ipynb', 'r', encoding='utf-8', errors='replace') as f:
    nb_txt = f.read()
print("File / pickle / csv mentions in notebook:", sorted(set(re.findall(r'[\w.-]+\.(?:pkl|csv|txt|json|ipynb)', nb_txt))))


```

```text
Imports in app.py: ['import streamlit as st', 'import joblib', 'import numpy as np', 'import re', 'from pathlib import Path']
File / pickle / csv mentions in app.py: ['svm_model.pkl', 'tfidf_vectorizer.pkl', 'svm_model.pkl', 'tfidf_vectorizer.pkl', 'svm_model.pkl', 'tfidf_vectorizer.pkl']
File / pickle / csv mentions in notebook: ['CEAS_08.csv', 'Phishing_Email.csv', 'svm_model.pkl', 'tfidf_vectorizer.pkl']


```

From your screenshot, the repository already has `README.md`, `app.py`, `phishing_detection_combined.ipynb`, `requirements.txt`, `svm_model.pkl`, `tfidf_vectorizer.pkl`, and `validate.py`. Notice `phishing_detection_combined.ipynb` is now the training notebook rather than `CEAS_08.csv`, and `validate.py` is included for spot-checking model predictions.

Here is the updated `README.md` matching the files shown in your GitHub file list.

# PhishGuard

A phishing email detector built for my CN6000 Final Year Project (BSc Computer Science). It uses a Streamlit web interface backed by a TF-IDF + Support Vector Machine (`LinearSVC`) classifier alongside a rule-based URL checker to catch suspicious links even when the email text looks clean.

## What it does

* **Text classification:** Combines the email subject and body and runs them through a `LinearSVC` model trained on 56,478 deduplicated emails (balanced 50/50 between `CEAS_08` and a Kaggle phishing dataset), hitting 99.02% accuracy and a 99.02% F1-score on the test split.
* **Confidence & risk levels:** Converts the SVM decision score into a confidence percentage via a sigmoid function and labels the email as High, Medium, or Low risk.
* **Keyword breakdown:** Pulls out the top 10 words/phrases in the email that pushed the model toward its decision.
* **URL checks & override:** Extracts any `http(s)` links and flags things like raw IP addresses, sketchy TLDs (`.xyz`, `.top`, `.tk`, etc.), brand impersonation, phishing keywords, excessive subdomains, and overly long URLs. If the ML model thinks an email is safe (`0`) but the URL risk score hits 30 or higher, it overrides the prediction and flags the email as **SUSPICIOUS — URL THREAT**.
* **Spot validation:** Includes `validate.py` to sample test emails, run predictions, and print confidence scores and pass/fail checks.

## Files in this repo

* `app.py` – The Streamlit app and URL heuristic logic
* `phishing_detection_combined.ipynb` – The Jupyter notebook used to clean and combine the datasets, train the SVM/Logistic Regression models, evaluate results, and export model artifacts
* `validate.py` – Script for running quick validation checks against sample email data
* `requirements.txt` – Python dependencies needed to run the project
* `svm_model.pkl` – Saved `LinearSVC` model (needed to run the app and validation script)
* `tfidf_vectorizer.pkl` – Saved `TfidfVectorizer` (needed to run the app and validation script)

## Setup & running locally

1. Install the required packages:
```bash
pip install -r requirements.txt

```


2. Make sure `svm_model.pkl` and `tfidf_vectorizer.pkl` are in the same folder as `app.py` and `validate.py`. (If you need to regenerate them, run the training pipeline in `phishing_detection_combined.ipynb` with `CEAS_08.csv` and `Phishing_Email.csv` and export both objects with `joblib.dump`.)
3. Start the app:
```bash
streamlit run app.py

```


4. Paste an email subject and/or body into the UI and click **Analyse Email**.
5. Optional—run the validation script:
```bash
python validate.py

```



## Model results

Evaluated on an 80/20 stratified split (56,478 emails total, TF-IDF with 10,000 max features and 1–2 n-grams):

| Model | Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- |
| **LinearSVC (Combined)** | 99.02% | 98.96% | 99.08% | 99.02% |
| **Logistic Regression (Combined)** | 98.72% | 98.65% | 98.78% | 98.72% |
| **LinearSVC (CEAS_08 only)** | 99.71% | 99.70% | 99.77% | 99.74% |

## Disclaimer & limitations

* **AI usage disclosure:** With module approval, AI was used responsibly as a development assistant to research project options, help isolate and fix bugs across modular code blocks, and iterate during testing—while keeping the scope manageable and structuring the system so it is clear to test and maintain.
* **Academic prototype only:** This is a university final year project built to demonstrate text classification and heuristic URL analysis—it is not a production security tool and shouldn't be relied on as an actual email defence system.
* **Dataset & real-world gap:** The 99%+ accuracy reflects performance on static historical datasets (`CEAS_08` and Kaggle). Modern phishing emails (such as AI-generated spear-phishing, image-only emails, or QR-code lures) look very different from the training data and will easily slip past a bag-of-words TF-IDF model.
* **Basic URL rules:** The URL checker only looks at surface-level string patterns (TLDs, keywords, length, IP hosts). It doesn't follow redirects, inspect webpage content, check domain age/WHOIS records, or query live threat-intelligence feeds.
* **No email header/attachment inspection:** The app only reads pasted subject and body text—it doesn't verify SPF/DKIM/DMARC records, sender spoofing, HTML obfuscation, or malicious attachments.
* **Uncalibrated confidence scores:** Confidence percentages are mapped using a basic sigmoid over `LinearSVC`'s raw `decision_function` rather than calibrated probabilities.

---

Note that `CEAS_08.csv` and `Phishing_Email.csv` are not listed in the screenshot (likely kept local or excluded due to dataset size), so `validate.py` and `phishing_detection_combined.ipynb` will need those CSV files present locally if run against raw data. If there are any other files you plan to upload next, share their names and I will add them.
