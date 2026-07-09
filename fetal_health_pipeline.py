"""
FETAL HEALTH CLASSIFICATION PIPELINE
-------------------------------------

This project focuses on predicting fetal health status using Machine Learning and Cardiotocography (CTG) data.
CTG records fetal heart rate and uterine contractions during pregnancy, helping doctors assess fetal well-being.

The objective is to classify fetal health into: 1)Normal, 2)Suspect, 3)Pathological categories based on 21 clinical features.
1)A Normal fetus shows healthy heart rate patterns, 
2)Suspect fetus may exhibit signs that require closer monitoring,
3)Pathological cases indicate abnormal patterns associated with fetal distress and may need immediate medical attention. 

Multiple machine learning models, including Logistic Regression, Random Forest, and XGBoost, were trained and compared to
identify the most accurate classifier.
The project also analyzes feature importance to understand which clinical indicators contribute most to prediction outcomes.

Pipeline steps:
  1. Data Collection  2. Data Cleaning  3. EDA  4. Feature Engineering
  5. Train-Test Split  6. Base Model Training  7. Hyperparameter Tuning
  8. Final Evaluation  9. Confusion Matrix & ROC  10. Feature Importance
  11. Biological Interpretation

Models: Logistic Regression, Random Forest, XGBoost (tuned via RandomizedSearchCV)
"""

import pandas as pd, numpy as np, matplotlib.pyplot as plt, os, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, roc_auc_score)
import xgboost as xgb
from scipy.stats import randint, uniform

# ---------- CONFIG ----------
INPUT = r"C:\Users\Yashika\Downloads\fetal_health.csv"
OUTPUT = r"D:\Xtra notes\AI ML Summer Training\PROJECT\project2"
VIZ = os.path.join(OUTPUT, "visualizations")
os.makedirs(VIZ, exist_ok=True)

# ---------- 1. DATA COLLECTION ----------
# Load the CTG dataset from CSV. Expects 21 numeric features + target column 'fetal_health' (classes 1, 2, 3).
print("=" * 55, "\nFETAL HEALTH CLASSIFICATION PIPELINE\n", "=" * 55)
df = pd.read_csv(INPUT)
print(f"Data: {df.shape[0]} rows, {df.shape[1]} cols")

# ---------- 2. DATA CLEANING ----------
# Check for missing values and duplicate rows. Drop duplicates if found.
print("\n[1] DATA CLEANING")
print(f"Missing: {df.isnull().sum().sum()}, Duplicates: {df.duplicated().sum()}")
df = df.drop_duplicates()
print(f"Shape after cleaning: {df.shape}")

# ---------- 3. EDA ----------
# Visualise class distribution (bar chart) and feature correlations (heatmap).
print("\n[2] EDA")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df['fetal_health'].value_counts().plot(kind='bar', ax=axes[0], color='navy')
axes[0].set_title('Class Distribution')
axes[0].set_xticklabels(['Normal(1)', 'Suspect(2)', 'Pathological(3)'], rotation=0)
numeric = df.select_dtypes(include=[np.number])
corr = numeric.corr()
im = axes[1].imshow(corr, cmap='RdBu_r', aspect='auto')
axes[1].set_title('Correlation Heatmap')
plt.colorbar(im, ax=axes[1], fraction=0.046)
plt.tight_layout()
plt.savefig(os.path.join(VIZ, "eda.png"), dpi=120)
plt.close()

# ---------- 4. FEATURE ENGINEERING ----------
# Separate features (X) and target (y). Map labels 1,2,3 -> 0,1,2 for XGBoost compatibility.
print("\n[3] FEATURE ENGINEERING")
X = df.drop('fetal_health', axis=1)
y = df['fetal_health'].values
# Map labels 1,2,3 -> 0,1,2 for XGBoost
y_mapped = y - 1
print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")

# ---------- 5. TRAIN-TEST SPLIT ----------
# 80/20 stratified split to preserve class proportions. Scale features for LR and RF (XGBoost uses raw data).
print("\n[4] TRAIN-TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------- HELPER ----------
# Train a model, predict on test set, and return metrics (accuracy, precision, recall, F1, ROC-AUC).
def evaluate(name, model, X_t, X_te, y_t, y_te):
    model.fit(X_t, y_t)
    pred = model.predict(X_te)
    prob = model.predict_proba(X_te)
    acc = accuracy_score(y_te, pred)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average='weighted')
    y_bin = label_binarize(y_te, classes=[0, 1, 2])
    auc = roc_auc_score(y_bin, prob, multi_class='ovr')
    print(f"  {name:25s} Acc:{acc:.4f}  F1:{f:.4f}  AUC:{auc:.4f}")
    return model, pred, prob, {'Accuracy': acc, 'Precision': p, 'Recall': r, 'F1-Score': f, 'ROC-AUC': auc}

# ---------- 6. MODEL TRAINING & COMPARISON ----------
# Train LR, RF, XGBoost with default hyperparameters for a baseline comparison.
# LR and RF receive scaled data; XGBoost receives unscaled data (tree-based, scale-invariant).
print("\n[5] MODEL TRAINING & COMPARISON")
X_train_dict = {'Logistic Regression': X_train_scaled, 'Random Forest': X_train_scaled, 'XGBoost': X_train}
X_test_dict  = {'Logistic Regression': X_test_scaled,  'Random Forest': X_test_scaled,  'XGBoost': X_test}

results = {}
for name, model in [('Logistic Regression', LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)),
                     ('Random Forest', RandomForestClassifier(class_weight='balanced', random_state=42)),
                     ('XGBoost', xgb.XGBClassifier(eval_metric='mlogloss', random_state=42))]:
    _, _, _, metrics = evaluate(name, model, X_train_dict[name], X_test_dict[name], y_train, y_test)
    results[name] = metrics

best_base = max(results, key=lambda k: results[k]['F1-Score'])
print(f"\n  >>> Best base: {best_base} (F1: {results[best_base]['F1-Score']:.4f})")

# ---------- 7. HYPERPARAMETER TUNING ----------
# Use RandomizedSearchCV with 5-fold stratified CV to tune each model.
# Scoring: f1_weighted (accounts for class imbalance).
print("\n[6] HYPERPARAMETER TUNING")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tuned_models = {}

# Logistic Regression
param_lr = {'C': uniform(0.01, 100), 'solver': ['lbfgs', 'liblinear'], 'penalty': ['l2']}
rs_lr = RandomizedSearchCV(LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42),
                           param_lr, n_iter=20, cv=cv, scoring='f1_weighted', random_state=42, n_jobs=-1)
rs_lr.fit(X_train_scaled, y_train)
tuned_models['Logistic Regression'] = rs_lr.best_estimator_
print(f"  Logistic Reg best params: {rs_lr.best_params_}")

# Random Forest
param_rf = {'n_estimators': randint(50, 300), 'max_depth': randint(3, 20),
            'min_samples_split': randint(2, 10), 'min_samples_leaf': randint(1, 5),
            'max_features': ['sqrt', 'log2']}
rs_rf = RandomizedSearchCV(RandomForestClassifier(class_weight='balanced', random_state=42),
                           param_rf, n_iter=20, cv=cv, scoring='f1_weighted', random_state=42, n_jobs=-1)
rs_rf.fit(X_train_scaled, y_train)
tuned_models['Random Forest'] = rs_rf.best_estimator_
print(f"  Random Forest best params: {rs_rf.best_params_}")

# XGBoost
param_xgb = {'n_estimators': randint(50, 300), 'max_depth': randint(3, 15),
             'learning_rate': uniform(0.01, 0.3), 'subsample': uniform(0.6, 0.4),
             'colsample_bytree': uniform(0.6, 0.4), 'gamma': uniform(0, 1)}
rs_xgb = RandomizedSearchCV(xgb.XGBClassifier(eval_metric='mlogloss', random_state=42),
                            param_xgb, n_iter=20, cv=cv, scoring='f1_weighted', random_state=42, n_jobs=-1)
rs_xgb.fit(X_train, y_train)
tuned_models['XGBoost'] = rs_xgb.best_estimator_
print(f"  XGBoost best params: {rs_xgb.best_params_}")

# ---------- 8. EVALUATION ----------
# Evaluate tuned models on the test set. Track the best model based on weighted F1-Score.
print("\n[7] EVALUATION - FINAL COMPARISON")
best_metrics = {}
best_model_name = None
best_f1 = -1

rows = []
for name, model in tuned_models.items():
    pred = model.predict(X_test_dict[name])
    prob = model.predict_proba(X_test_dict[name])
    acc = accuracy_score(y_test, pred)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average='weighted')
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    auc = roc_auc_score(y_bin, prob, multi_class='ovr')
    rows.append({'Model': name, 'Accuracy': acc, 'Precision': p, 'Recall': r, 'F1-Score': f, 'ROC-AUC': auc})
    if f > best_f1:
        best_f1 = f
        best_model_name = name
        best_metrics = {'model': model, 'y_pred': pred, 'y_prob': prob,
                        'Accuracy': acc, 'Precision': p, 'Recall': r, 'F1-Score': f, 'ROC-AUC': auc,
                        'params': model.get_params()}

comparison_df = pd.DataFrame(rows).set_index('Model')
print(f"\n  >>> Best Tuned: {best_model_name} (F1: {best_f1:.4f})\n")
print(comparison_df.to_string(float_format=lambda x: f"{x:.4f}"))

comparison_df.to_csv(os.path.join(OUTPUT, "model_comparison.csv"))

# Grouped bar chart comparing all tuned models across Accuracy, F1-Score, and ROC-AUC.
fig, ax = plt.subplots(figsize=(8, 5))
metrics_to_plot = ['Accuracy', 'F1-Score', 'ROC-AUC']
x = np.arange(len(metrics_to_plot))
width = 0.25
colors = ['#4C72B0', '#DD8452', '#55A868']
for i, (name, color) in enumerate(zip(comparison_df.index, colors)):
    ax.bar(x + i * width, comparison_df.loc[name, metrics_to_plot], width, label=name, color=color)
ax.set_xticks(x + width)
ax.set_xticklabels(metrics_to_plot)
ax.set_ylim(0.6, 1.0)
ax.set_ylabel('Score')
ax.set_title('Model Comparison (Tuned)')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(VIZ, "model_comparison.png"), dpi=120)
plt.close()

# ---------- 9. CONFUSION MATRIX & ROC ----------
# Confusion matrix (left) and One-vs-Rest ROC curves (right) for the best tuned model.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y_test, best_metrics['y_pred'],
                                        display_labels=['Normal', 'Suspect', 'Pathological'],
                                        cmap='Blues', ax=axes[0])
axes[0].set_title(f'Confusion Matrix - {best_model_name}')

y_bin = label_binarize(y_test, classes=[0, 1, 2])
class_names = ['Normal', 'Suspect', 'Pathological']
for i in range(3):
    fpr, tpr, _ = roc_curve(y_bin[:, i], best_metrics['y_prob'][:, i])
    auc = roc_auc_score(y_bin[:, i], best_metrics['y_prob'][:, i])
    axes[1].plot(fpr, tpr, label=f'{class_names[i]} (AUC={auc:.3f})', linewidth=2)
axes[1].plot([0, 1], [0, 1], 'k--')
axes[1].set_title(f'ROC Curves - {best_model_name}')
axes[1].set_xlabel('FPR')
axes[1].set_ylabel('TPR')
axes[1].legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(VIZ, "confusion_roc.png"), dpi=120)
plt.close()

# ---------- 10. CLASSIFICATION REPORT ----------
# Per-class precision, recall, F1 for the best model, saved to text file.
print("\nClassification Report:")
report = classification_report(y_test, best_metrics['y_pred'],
                                target_names=['Normal', 'Suspect', 'Pathological'])
print(report)
with open(os.path.join(OUTPUT, "classification_report.txt"), 'w') as f:
    f.write(f"Best: {best_model_name}\nParams: {best_metrics['params']}\n\n{report}")

# ---------- 11. FEATURE IMPORTANCE ----------
# Extract feature importance (or coefficient magnitude for LR). Plot and save ranked features.
print("\n[8] FEATURE IMPORTANCE")
if hasattr(best_metrics['model'], 'feature_importances_'):
    imp = best_metrics['model'].feature_importances_
    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': imp}).sort_values('Importance', ascending=True)
    plt.figure(figsize=(8, 8))
    plt.barh(feat_df['Feature'], feat_df['Importance'], color=plt.cm.viridis(np.linspace(0.2, 0.9, len(feat_df))))
    plt.xlabel('Importance')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ, "feature_importance.png"), dpi=120)
    plt.close()
    feat_df.to_csv(os.path.join(OUTPUT, "feature_importance.csv"), index=False)
    print("Top 5:\n", feat_df.tail(5).to_string(index=False))
elif best_model_name == 'Logistic Regression':
    coef_mean = np.mean(np.abs(best_metrics['model'].coef_), axis=0)
    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': coef_mean}).sort_values('Importance', ascending=True)
    print("Top 5:\n", feat_df.tail(5).to_string(index=False))

# ---------- 12. BIOLOGICAL INTERPRETATION ----------
# Map model predictions back to clinical context and document limitations.
print("\n[9] BIOLOGICAL INTERPRETATION")
interp = """
BIOLOGICAL INTERPRETATION
- CTG monitors fetal heart rate & uterine contractions
- Abnormal variability & decelerations indicate fetal distress
- 1=Normal (routine), 2=Suspect (observe), 3=Pathological (intervene)
- Model automates CTG screening with high sensitivity for pathological cases
- Limitations: single dataset, class imbalance, always combine with clinical judgment
"""
print(interp)
with open(os.path.join(OUTPUT, "interpretation.txt"), 'w') as f:
    f.write(interp.strip())

# ---------- 13. SUMMARY ----------
# Print and save a concise summary of dataset, best model, and output files.
print("=" * 55)
summary = f"""
Dataset:     {df.shape[0]} samples, {df.shape[1]} cols
Best Model:  {best_model_name}
Accuracy:    {best_metrics['Accuracy']:.4f}
F1-Score:    {best_metrics['F1-Score']:.4f}
ROC-AUC:     {best_metrics['ROC-AUC']:.4f}

Output:\n  - {OUTPUT}\\model_comparison.csv\n  - {OUTPUT}\\classification_report.txt\n  - {OUTPUT}\\feature_importance.csv\n  - {OUTPUT}\\interpretation.txt\n  - {VIZ}\\*.png
"""
print(summary)
with open(os.path.join(OUTPUT, "summary.txt"), 'w') as f:
    f.write(summary)
print("PIPELINE COMPLETED!")
