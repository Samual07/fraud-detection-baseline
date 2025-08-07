# Credit Card Fraud Detection — Logistic Regression Baseline

This repo contains a clean, end‑to‑end baseline for credit‑card fraud detection on the well‑known dataset with `Class` as the target (1 = fraud, 0 = non‑fraud). The notebook walks through: EDA → feature prep → stratified split → baseline model → PR‑AUC/ROC‑AUC → threshold tuning → confusion matrix → model save.

> **Why this matters:** Fraud is extremely imbalanced. We focus on **precision–recall (PR) performance** and choose a decision threshold to meet a precision target while maximizing recall.

## 🗂️ Project Structure
```
.
├─ data/                 # put creditcard.csv here (NOT in Git)
├─ models/               # saved model/threshold (ignored by Git)
├─ Fraud_Detection_Baseline.ipynb
├─ requirements.txt
└─ .gitignore
```

## 📦 Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Place the dataset at: `data/creditcard.csv` (do **not** commit raw data).

## ▶️ How to Run
Open the notebook and **Run All**. It will:
1. Engineer basic features (drop `Time`, add `Hour`, scale `Amount`)
2. Create a **stratified** train/validation split
3. Train **LogisticRegression(class_weight='balanced')** inside a `Pipeline` with scaling
4. Evaluate **ROC‑AUC** and **PR‑AUC**
5. Tune the threshold for **high precision** (e.g., ≥ 0.90) and report precision/recall
6. Show the confusion matrix and PR curve
7. Save the model + threshold to `models/logreg_pipeline.joblib`

## 📊 Interpreting Results
- **ROC‑AUC**: ranking quality overall (0.5 = random, 1.0 = perfect)
- **PR‑AUC**: preferred for rare fraud; higher is better
- **Threshold**: chosen to hit a precision target, then maximize recall

_Add your actual numbers here after running:_
```
ROC‑AUC: 0.____
PR‑AUC : 0.____
Precision@chosen_threshold: 0.___
Recall@chosen_threshold   : 0.___
```

## 🔧 Next Steps (nice portfolio extras)
- Add a second model (RandomForest/XGBoost) and compare PR‑AUC
- Calibrate probabilities (e.g., `CalibratedClassifierCV`)
- SHAP/Permutation importance for interpretability
- Export PR curve as an image and embed it in this README

## ⚠️ Data & Model Files
- Do **not** commit `data/creditcard.csv`
- Large artifacts in `models/` should stay out of Git (use `.gitignore`)

## 📝 License
MIT (or your choice)
