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
