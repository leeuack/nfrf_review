"""
Predictive Analysis (Logistic Regression, ROC)
==============================================
This script performs predictive modeling:
1. Logistic regression with odds ratios
2. ROC curves for single variables
3. AUC comparison across variables
4. Outlier/misfit detection

Run for understanding which features predict Serious games.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from scipy.spatial.distance import mahalanobis

# ============================================================
# Setup
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
np.random.seed(42)

output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# ============================================================
# Load and Prepare Data
# ============================================================
print("=" * 70)
print("PREDICTIVE ANALYSIS")
print("=" * 70)

df = pd.read_csv('precedent_game_review_V3_coded.csv', header=1)
if df.columns[0] == '' or pd.isna(df.columns[0]) or 'Unnamed' in str(df.columns[0]):
    df = df.iloc[:, 1:]

first_col = df.columns[0]
if first_col != 'Game Name':
    df = df.rename(columns={first_col: 'Game Name'})

game_names = df['Game Name'].values

# Identify numeric columns
numeric_cols = []
for col in df.columns:
    if col == 'Game Name':
        continue
    try:
        has_comma = df[col].astype(str).str.contains(',').any()
        if not has_comma:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            if df[col].notna().sum() > 0:
                numeric_cols.append(col)
    except:
        pass

feature_cols = [c for c in numeric_cols if c != 'Serious?']
X_full = df[feature_cols].copy()
y = df['Serious?'].copy()

mask = X_full.notna().all(axis=1) & y.notna()
X = X_full[mask].astype(float)
y_clean = y[mask].astype(int)
game_names_clean = game_names[mask]

n_games = len(X)
print(f"\nDataset: {n_games} games, {len(feature_cols)} features")

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# 1. Logistic Regression
# ============================================================
print("\n" + "=" * 70)
print("1. LOGISTIC REGRESSION")
print("=" * 70)
print("""
LOGISTIC REGRESSION predicts P(Serious) from features.

Odds Ratio (OR):
  - OR = 1: No effect
  - OR > 1: Higher value = more likely Serious
  - OR < 1: Higher value = less likely Serious
""")

logreg = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
logreg.fit(X_scaled, y_clean)

# Cross-validation
cv_scores = cross_val_score(logreg, X_scaled, y_clean, cv=5, scoring='accuracy')
print(f"\n5-fold CV Accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

# Coefficients and odds ratios
logreg_results = pd.DataFrame({
    'Variable': feature_cols,
    'Coefficient': logreg.coef_[0],
    'Odds_Ratio': np.exp(logreg.coef_[0]),
    'Abs_Coef': np.abs(logreg.coef_[0])
}).sort_values('Abs_Coef', ascending=False).round(4)

logreg_results.to_csv(output_dir / 'logistic_regression_results.csv', index=False, encoding='utf-8-sig')
print("  Saved: logistic_regression_results.csv")

print(f"\n{'Variable':<25} {'Coef':>10} {'Odds Ratio':>12} {'Interpretation':<30}")
print("-" * 80)
for _, row in logreg_results.iterrows():
    if row['Odds_Ratio'] > 1:
        interp = f"Higher = {row['Odds_Ratio']:.2f}x more likely Serious"
    else:
        interp = f"Higher = {1/row['Odds_Ratio']:.2f}x less likely Serious"
    print(f"{row['Variable']:<25} {row['Coefficient']:>10.3f} {row['Odds_Ratio']:>12.3f} {interp:<30}")

# Figure: Odds Ratio plot
fig, ax = plt.subplots(figsize=(10, 7))
logreg_sorted = logreg_results.sort_values('Odds_Ratio')
y_pos = np.arange(len(logreg_sorted))
colors = ['#E74C3C' if or_ > 1 else '#4A90D9' for or_ in logreg_sorted['Odds_Ratio']]
ax.barh(y_pos, logreg_sorted['Odds_Ratio'], color=colors, alpha=0.8, edgecolor='black')
ax.axvline(1, color='black', linestyle='--', linewidth=2)
ax.set_yticks(y_pos)
ax.set_yticklabels(logreg_sorted['Variable'])
ax.set_xlabel('Odds Ratio')
ax.set_title('Logistic Regression: Odds Ratios\n(Red = increases odds, Blue = decreases)', fontsize=12, fontweight='bold')
for i, (idx, row) in enumerate(logreg_sorted.iterrows()):
    ax.text(row['Odds_Ratio'] + 0.05, i, f'{row["Odds_Ratio"]:.2f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(output_dir / '20_logistic_odds_ratios.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 20_logistic_odds_ratios.png")

# ============================================================
# 2. ROC Analysis (Single Variables)
# ============================================================
print("\n" + "=" * 70)
print("2. ROC ANALYSIS (SINGLE VARIABLE DISCRIMINATION)")
print("=" * 70)
print("""
AUC (Area Under ROC Curve):
  - AUC = 0.5: Random guessing
  - AUC = 0.7-0.8: Acceptable
  - AUC = 0.8-0.9: Good
  - AUC > 0.9: Excellent
""")

roc_results = []
for col in feature_cols:
    values = X[col].values
    auc = roc_auc_score(y_clean, values)
    if auc < 0.5:
        auc_adj = 1 - auc
        direction = 'Lower = Serious'
    else:
        auc_adj = auc
        direction = 'Higher = Serious'
    
    roc_results.append({'Variable': col, 'AUC_raw': auc, 'AUC_adjusted': auc_adj, 'Direction': direction})

roc_df = pd.DataFrame(roc_results).sort_values('AUC_adjusted', ascending=False).round(4)
roc_df.to_csv(output_dir / 'roc_single_variable.csv', index=False, encoding='utf-8-sig')
print("  Saved: roc_single_variable.csv")

print(f"\n{'Variable':<25} {'AUC':>8} {'Direction':<20}")
print("-" * 55)
for _, row in roc_df.iterrows():
    print(f"{row['Variable']:<25} {row['AUC_adjusted']:>8.3f} {row['Direction']:<20}")

# Figure: ROC curves for top variables
fig, ax = plt.subplots(figsize=(10, 8))
top_vars = roc_df.head(5)['Variable'].tolist()
colors = plt.cm.Set1(np.linspace(0, 1, len(top_vars)))

for col, color in zip(top_vars, colors):
    values = X[col].values
    auc = roc_auc_score(y_clean, values)
    if auc < 0.5:
        values = -values
        auc = 1 - auc
    fpr, tpr, _ = roc_curve(y_clean, values)
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{col} (AUC={auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.5)')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves: Top 5 Single-Variable Predictors', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / '21_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 21_roc_curves.png")

# Figure: AUC bar chart
fig, ax = plt.subplots(figsize=(10, 6))
roc_sorted = roc_df.sort_values('AUC_adjusted', ascending=True)
y_pos = np.arange(len(roc_sorted))
colors = ['#2ECC71' if auc > 0.8 else '#F39C12' if auc > 0.7 else '#95A5A6' for auc in roc_sorted['AUC_adjusted']]
ax.barh(y_pos, roc_sorted['AUC_adjusted'], color=colors, alpha=0.8, edgecolor='black')
ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Random')
ax.axvline(0.7, color='orange', linestyle=':', linewidth=2, label='Acceptable')
ax.axvline(0.8, color='green', linestyle=':', linewidth=2, label='Good')
ax.set_yticks(y_pos)
ax.set_yticklabels(roc_sorted['Variable'])
ax.set_xlabel('AUC')
ax.set_xlim(0.4, 1.0)
ax.set_title('Single Variable Discrimination Power (AUC)', fontsize=12, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(output_dir / '22_auc_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 22_auc_comparison.png")

# ============================================================
# 3. Outlier Detection
# ============================================================
print("\n" + "=" * 70)
print("3. OUTLIER / MISFIT DETECTION")
print("=" * 70)
print("""
Finding games that don't fit their category:
- Serious games with low P(Serious) = "Non-Serious-like"
- Non-Serious games with high P(Serious) = "Serious-like"
""")

# Predicted probabilities
pred_probs = logreg.predict_proba(X_scaled)[:, 1]

# Mahalanobis distance
cov_matrix = np.cov(X_scaled.T)
cov_inv = np.linalg.pinv(cov_matrix)
mean_vec = X_scaled.mean(axis=0)
mahal_distances = [mahalanobis(x, mean_vec, cov_inv) for x in X_scaled]

# Create outlier dataframe
outlier_df = pd.DataFrame({
    'Game': game_names_clean,
    'Serious?': y_clean.values,
    'P_Serious': pred_probs,
    'Mahalanobis_Distance': mahal_distances,
    'Prediction_Correct': (pred_probs > 0.5) == y_clean.values
})

for col in feature_cols:
    outlier_df[col] = X[col].values

outlier_df.to_csv(output_dir / 'game_outlier_analysis.csv', index=False, encoding='utf-8-sig')
print("  Saved: game_outlier_analysis.csv")

# Identify misfits
misfit_serious = outlier_df[(outlier_df['Serious?'] == 1) & (outlier_df['P_Serious'] < 0.5)]
misfit_nonserious = outlier_df[(outlier_df['Serious?'] == 0) & (outlier_df['P_Serious'] > 0.5)]

print("\n--- MISFIT SERIOUS GAMES (P(Serious) < 0.5) ---")
if len(misfit_serious) > 0:
    for _, row in misfit_serious.iterrows():
        print(f"  - {row['Game']}: P={row['P_Serious']:.2f}")
else:
    print("  None found")

print("\n--- MISFIT NON-SERIOUS GAMES (P(Serious) > 0.5) ---")
if len(misfit_nonserious) > 0:
    for _, row in misfit_nonserious.iterrows():
        print(f"  - {row['Game']}: P={row['P_Serious']:.2f}")
else:
    print("  None found")

# Figure: Outlier visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
s_probs = outlier_df[outlier_df['Serious?'] == 1]['P_Serious']
ns_probs = outlier_df[outlier_df['Serious?'] == 0]['P_Serious']
parts = ax.violinplot([ns_probs, s_probs], positions=[0, 1], showmeans=True)
colors = ['#4A90D9', '#E74C3C']
for pc, color in zip(parts['bodies'], colors):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)
for i, (probs, color) in enumerate(zip([ns_probs, s_probs], colors)):
    jitter = np.random.uniform(-0.1, 0.1, len(probs))
    ax.scatter([i]*len(probs) + jitter, probs, color=color, alpha=0.5, s=30, edgecolors='black')
ax.axhline(0.5, color='gray', linestyle='--')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Non-Serious', 'Serious'])
ax.set_ylabel('Predicted P(Serious)')
ax.set_title('Model Predictions by Actual Category', fontsize=11, fontweight='bold')

ax = axes[1]
mahal_threshold = np.percentile(mahal_distances, 90)
ax.hist(outlier_df[outlier_df['Serious?'] == 0]['Mahalanobis_Distance'], bins=15, alpha=0.7, color='#4A90D9', label='Non-Serious')
ax.hist(outlier_df[outlier_df['Serious?'] == 1]['Mahalanobis_Distance'], bins=15, alpha=0.7, color='#E74C3C', label='Serious')
ax.axvline(mahal_threshold, color='black', linestyle='--', linewidth=2, label=f'90th pct ({mahal_threshold:.1f})')
ax.set_xlabel('Mahalanobis Distance')
ax.set_ylabel('Frequency')
ax.set_title('Multivariate Outlier Detection', fontsize=11, fontweight='bold')
ax.legend()

plt.tight_layout()
plt.savefig(output_dir / '23_outlier_detection.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 23_outlier_detection.png")

print("\n" + "=" * 70)
print("PREDICTIVE ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nBest single predictor: {roc_df.iloc[0]['Variable']} (AUC={roc_df.iloc[0]['AUC_adjusted']:.3f})")
print(f"Logistic CV Accuracy: {cv_scores.mean():.1%}")
