# Fetal Health Classification

A machine learning pipeline that classifies fetal health status from Cardiotocography (CTG) data, helping flag pregnancies that may need closer monitoring or intervention.

---

## Overview

Cardiotocography (CTG) records fetal heart rate and uterine contractions during pregnancy and is a standard tool for assessing fetal well-being. This project trains and compares ML classifiers to automatically categorize CTG readings into three clinical classes:

| Class | Label | Meaning |
|-------|-------|---------|
| 1 | **Normal** | Healthy heart rate patterns |
| 2 | **Suspect** | Signs that warrant closer monitoring |
| 3 | **Pathological** | Abnormal patterns associated with fetal distress; may need immediate attention |

Three models — Logistic Regression, Random Forest, and XGBoost — are trained, tuned, and compared, with the goal of identifying the most reliable classifier and understanding which clinical indicators drive its predictions.

## Dataset

- **Source:** Kaggle — Fetal Health Classification dataset (`fetal_health.csv`), originally derived from the UCI Machine Learning Repository's Cardiotocography Data Set
- **Input:** CSV file with 21 numeric CTG-derived clinical features plus a `fetal_health` target column (classes 1, 2, 3)
- **Size:** 2,126 records × 22 columns originally; after removing 13 duplicate rows, 2,113 samples with 21 input features + 1 target remain
- **Class balance:** Imbalanced — the majority of samples are Normal, with Suspect and Pathological cases much less common
- Not included in this repository — see [Setup](#setup) to point the script at your own copy

## Pipeline

| Step | What it does |
|------|---------------|
| 1. Data Collection | Loads the CTG dataset from CSV |
| 2. Data Cleaning | Checks for missing values and duplicate rows; drops duplicates |
| 3. EDA | Visualizes class distribution and a feature correlation heatmap |
| 4. Feature Engineering | Splits features/target; remaps labels 1–3 → 0–2 for XGBoost compatibility |
| 5. Train-Test Split | 80/20 stratified split; features scaled with `StandardScaler` for LR and RF (XGBoost uses raw/unscaled data) |
| 6. Base Model Training | Trains Logistic Regression, Random Forest, and XGBoost with default hyperparameters as a baseline |
| 7. Hyperparameter Tuning | `RandomizedSearchCV` (20 iterations, 5-fold stratified CV, `f1_weighted` scoring) for each model |
| 8. Final Evaluation | Compares tuned models on the held-out test set; selects the best by weighted F1-Score |
| 9. Confusion Matrix & ROC | Confusion matrix and one-vs-rest ROC curves (per class) for the best model |
| 10. Feature Importance | Ranks features by importance (tree models) or coefficient magnitude (Logistic Regression) |
| 11. Biological Interpretation | Maps predictions back to clinical context and documents limitations |

## Models Used

- **Logistic Regression** — `class_weight='balanced'`, tuned over `C`, `solver`, `penalty`
- **Random Forest** — `class_weight='balanced'`, tuned over number of trees, depth, split/leaf sizes, feature sampling
- **XGBoost** — tuned over trees, depth, learning rate, subsample/column sampling, `gamma`

All three use `class_weight='balanced'` (or equivalent) and weighted F1/AUC metrics to account for class imbalance across Normal/Suspect/Pathological.

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
xgboost
scipy
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set the input/output paths as environment variables (no code editing needed):

   **macOS/Linux:**
   ```bash
   export FETAL_HEALTH_INPUT="/path/to/fetal_health.csv"
   export FETAL_HEALTH_OUTPUT="/path/to/output/folder"
   ```

   **Windows (PowerShell):**
   ```powershell
   $env:FETAL_HEALTH_INPUT="C:\path\to\fetal_health.csv"
   $env:FETAL_HEALTH_OUTPUT="C:\path\to\output\folder"
   ```

   If left unset, the script defaults to `./data/fetal_health.csv` for input and `./output` for output — so it also runs out of the box if you drop the CSV into a local `data/` folder.
3. Run the pipeline:
   ```bash
   python fetal_health_pipeline.py
   ```

## Output

Running the script produces:

**In `OUTPUT/`:**
- `model_comparison.csv` — Accuracy, Precision, Recall, F1, ROC-AUC for each tuned model
- `classification_report.txt` — per-class precision/recall/F1 for the best model
- `feature_importance.csv` — ranked feature importances
- `interpretation.txt` — biological/clinical interpretation notes
- `summary.txt` — dataset size, best model, and headline metrics

**In `OUTPUT/visualizations/`:**
- `eda.png` — class distribution + correlation heatmap
- `model_comparison.png` — grouped bar chart comparing tuned models
- `confusion_roc.png` — confusion matrix + ROC curves for the best model
- `feature_importance.png` — horizontal bar chart of top features

## Results

- **Best model:** XGBoost
- **Test Accuracy:** 95.51%
- **Test F1-Score (weighted):** 95.30%
- **Test ROC-AUC (OvR):** 99.11%

Per-class recall: **Normal 0.99**, **Pathological 0.94**, **Suspect 0.74**. The lower Suspect recall reflects it being the smaller, less clearly separated class — Normal and Pathological cases are cleanly distinguished, while Suspect sits between the two.

The most influential features (by XGBoost feature importance, consistent with clinical knowledge of fetal monitoring) were: Histogram Mean, Abnormal Short-Term Variability, Prolonged Decelerations, Mean Value of Short-Term Variability, and Percentage of Time with Abnormal Long-Term Variability.

## Clinical Context & Limitations

- CTG monitors fetal heart rate and uterine contractions; abnormal variability and decelerations are markers of fetal distress.
- The model is intended to **assist**, not replace, clinical judgment — it automates initial CTG screening, particularly aiming for high sensitivity on the Pathological class where missed cases carry the highest risk.
- **Limitations:** trained on a single dataset, with class imbalance (Pathological cases are the rarest), so results should always be validated against and combined with clinical judgment rather than used as a standalone diagnostic tool.

## Future Work

- Validate on external/multi-center CTG datasets to check generalization
- Explore cost-sensitive learning or threshold tuning to further prioritize recall on the Pathological class
- Add SHAP-based explainability to complement the built-in feature importance rankings
