"""
Principal Component Analysis (PCA)
==================================
This script performs PCA to find latent dimensions:
1. Standardization explanation
2. Variance explained (scree plot)
3. Loadings analysis (how variables contribute to PCs)
4. Score plots (games in PC space)
5. Biplot (scores + loadings together)

Run after analyze_data.py for dimensionality reduction insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================
# Setup
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# ============================================================
# Load and Prepare Data
# ============================================================
print("=" * 70)
print("PRINCIPAL COMPONENT ANALYSIS (PCA)")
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
n_serious = y_clean.sum()
n_nonserious = n_games - n_serious

print(f"\nDataset: {n_games} games, {len(feature_cols)} features")
print(f"Features: {feature_cols}")

# ============================================================
# Standardization
# ============================================================
print("\n" + "=" * 70)
print("STEP 1: STANDARDIZATION")
print("=" * 70)
print("""
WHY STANDARDIZE?
Variables have different scales (Moddability: 0-2, Temporal Setting: 0-8).
Without standardization, larger-scale variables dominate PCA.
Z-score: (value - mean) / std -> mean=0, std=1 for all variables.
""")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Original vs Standardized statistics:")
print(f"{'Variable':<25} {'Orig Mean':>10} {'Orig SD':>10} {'Std Mean':>10} {'Std SD':>10}")
print("-" * 70)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
for col in feature_cols:
    print(f"{col:<25} {X[col].mean():>10.2f} {X[col].std():>10.2f} {X_scaled_df[col].mean():>10.2f} {X_scaled_df[col].std():>10.2f}")

# ============================================================
# PCA Computation
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: PCA COMPUTATION")
print("=" * 70)

pca = PCA()
pca.fit(X_scaled)

eigenvalues = pca.explained_variance_
var_ratio = pca.explained_variance_ratio_
cumvar = np.cumsum(var_ratio)

print("""
INTERPRETING PCA RESULTS:
- Eigenvalue: Variance captured by each PC (Kaiser criterion: keep if > 1)
- Variance Ratio: Proportion of total variance
- Cumulative: Running total (aim for 70-80%)
""")

print(f"{'PC':<6} {'Eigenvalue':>12} {'Var Ratio':>12} {'Cumulative':>12}")
print("-" * 44)
for i in range(len(feature_cols)):
    kaiser = "*" if eigenvalues[i] > 1 else ""
    print(f"PC{i+1:<4} {eigenvalues[i]:>12.3f} {var_ratio[i]*100:>11.1f}% {cumvar[i]*100:>11.1f}% {kaiser}")

# Save variance explained
var_df = pd.DataFrame({
    'PC': [f'PC{i+1}' for i in range(len(feature_cols))],
    'Eigenvalue': eigenvalues,
    'Variance_Ratio': var_ratio,
    'Cumulative_Variance': cumvar
}).round(4)
var_df.to_csv(output_dir / 'pca_variance_explained.csv', index=False, encoding='utf-8-sig')
print("\nSaved: pca_variance_explained.csv")

# ============================================================
# Loadings
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: PCA LOADINGS")
print("=" * 70)
print("""
WHAT ARE LOADINGS?
Coefficients showing how each original variable contributes to each PC.
Loading near +1/-1 = strong contribution; near 0 = weak contribution.
Variables with similar loadings "move together" in the data.
""")

loadings = pd.DataFrame(
    pca.components_.T,
    index=feature_cols,
    columns=[f'PC{i+1}' for i in range(len(feature_cols))]
)
loadings.to_csv(output_dir / 'pca_loadings.csv', encoding='utf-8-sig')
print("\nSaved: pca_loadings.csv")

print("\nLoadings (first 4 PCs):")
print(loadings.iloc[:, :4].round(3).to_string())

# ============================================================
# Scores
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: PCA SCORES")
print("=" * 70)
print("""
WHAT ARE SCORES?
Coordinates of each game in the new PC space.
High score on PC1 = high on variables with positive PC1 loadings.
""")

X_pca = pca.transform(X_scaled)
scores_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(len(feature_cols))])
scores_df.insert(0, 'Game', game_names_clean)
scores_df['Serious?'] = y_clean.values
scores_df.to_csv(output_dir / 'pca_scores.csv', index=False, encoding='utf-8-sig')
print("\nSaved: pca_scores.csv")

# ============================================================
# Visualizations
# ============================================================
print("\n" + "=" * 70)
print("GENERATING PCA VISUALIZATIONS")
print("=" * 70)

# Figure: Scree Plot
fig, ax = plt.subplots(figsize=(10, 6))
x_pos = np.arange(1, len(var_ratio) + 1)

bars = ax.bar(x_pos, var_ratio * 100, alpha=0.7, color='steelblue', edgecolor='black')
ax2 = ax.twinx()
ax2.plot(x_pos, cumvar * 100, 'ro-', markersize=8, linewidth=2, label='Cumulative')
ax2.axhline(70, color='green', linestyle='--', alpha=0.7)
ax2.axhline(80, color='orange', linestyle='--', alpha=0.7)

kaiser_threshold = (1 / len(feature_cols)) * 100
ax.axhline(kaiser_threshold, color='red', linestyle=':', alpha=0.7)

ax.set_xlabel('Principal Component', fontsize=12)
ax.set_ylabel('Variance Explained (%)', fontsize=12, color='steelblue')
ax2.set_ylabel('Cumulative Variance (%)', fontsize=12, color='red')
ax.set_xticks(x_pos)
ax.set_title('PCA Scree Plot', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '06_pca_scree_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 06_pca_scree_plot.png")

# Figure: Loadings Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(loadings.iloc[:, :4], annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, vmin=-1, vmax=1, ax=ax, linewidths=0.5)
ax.set_title('PCA Loadings: Variable Contributions to Components', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '07_pca_loadings_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 07_pca_loadings_heatmap.png")

# Figure: Score Plot (PC1 vs PC2)
fig, ax = plt.subplots(figsize=(12, 9))
colors = ['#4A90D9' if s == 0 else '#E74C3C' for s in y_clean]
ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.7, s=80, edgecolors='black', linewidths=0.5)

# Label extreme points
n_labels = 5
for idx in np.argsort(X_pca[:, 0])[-n_labels:]:
    ax.annotate(game_names_clean[idx], (X_pca[idx, 0], X_pca[idx, 1]), fontsize=7, alpha=0.8)
for idx in np.argsort(X_pca[:, 0])[:n_labels]:
    ax.annotate(game_names_clean[idx], (X_pca[idx, 0], X_pca[idx, 1]), fontsize=7, alpha=0.8)

ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=12)
ax.set_title('PCA Score Plot: Games in PC Space\n(Blue = Non-Serious, Red = Serious)', fontsize=14, fontweight='bold')

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#4A90D9', label=f'Non-Serious (n={n_nonserious})'),
                   Patch(facecolor='#E74C3C', label=f'Serious (n={n_serious})')]
ax.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.savefig(output_dir / '08_pca_score_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 08_pca_score_plot.png")

# Figure: Biplot
fig, ax = plt.subplots(figsize=(14, 10))
ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.5, s=50, edgecolors='black', linewidths=0.3)

arrow_scale = 4
for i, col in enumerate(feature_cols):
    ax.arrow(0, 0, loadings.iloc[i, 0] * arrow_scale, loadings.iloc[i, 1] * arrow_scale,
             head_width=0.15, head_length=0.1, fc='darkgreen', ec='darkgreen', linewidth=2)
    ax.text(loadings.iloc[i, 0] * arrow_scale * 1.15, loadings.iloc[i, 1] * arrow_scale * 1.15,
            col, fontsize=9, fontweight='bold', color='darkgreen', ha='center')

ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=12)
ax.set_title('PCA Biplot: Scores + Loadings\n(Arrows show variable directions)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '09_pca_biplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 09_pca_biplot.png")

print("\n" + "=" * 70)
print("PCA ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nKey findings:")
print(f"  - PC1 explains {var_ratio[0]*100:.1f}% of variance")
print(f"  - PC2 explains {var_ratio[1]*100:.1f}% of variance")
print(f"  - First 4 PCs explain {cumvar[3]*100:.1f}% of variance")
