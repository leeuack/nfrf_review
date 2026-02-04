"""
Within-Group Variation Analysis
================================
This script analyzes variation WITHIN Serious games:
1. What differentiates Serious games from each other?
2. PCA on Serious games only
3. Coefficient of variation for each feature
4. Feature interactions with Serious

Run for understanding heterogeneity among Serious games.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import pointbiserialr

# ============================================================
# Setup
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
np.random.seed(42)

output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# ============================================================
# Load Data
# ============================================================
print("=" * 70)
print("WITHIN-GROUP VARIATION ANALYSIS")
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

# Split by group
serious_mask = y_clean == 1
X_serious = X[serious_mask]
X_nonserious = X[~serious_mask]
game_names_serious = game_names_clean[serious_mask]

n_serious = serious_mask.sum()
print(f"\nSerious games: {n_serious}")

# ============================================================
# 1. Variation Statistics
# ============================================================
print("\n" + "=" * 70)
print("1. VARIATION WITHIN SERIOUS GAMES")
print("=" * 70)
print("""
Coefficient of Variation (CV) = SD / Mean
Higher CV = more heterogeneous among Serious games
""")

variation_stats = []
for col in feature_cols:
    s_vals = X_serious[col]
    mean_val = s_vals.mean()
    std_val = s_vals.std()
    cv = std_val / mean_val if mean_val != 0 else np.nan
    
    variation_stats.append({
        'Variable': col,
        'Mean': mean_val,
        'SD': std_val,
        'CV': cv,
        'Min': s_vals.min(),
        'Max': s_vals.max(),
        'Range': s_vals.max() - s_vals.min()
    })

variation_df = pd.DataFrame(variation_stats).round(3).sort_values('CV', ascending=False)
variation_df.to_csv(output_dir / 'within_serious_variation.csv', index=False, encoding='utf-8-sig')
print("  Saved: within_serious_variation.csv")

print(f"\n{'Variable':<25} {'Mean':>8} {'SD':>8} {'CV':>8} {'Range':>8}")
print("-" * 60)
for _, row in variation_df.iterrows():
    print(f"{row['Variable']:<25} {row['Mean']:>8.2f} {row['SD']:>8.2f} {row['CV']:>8.2f} {row['Range']:>8.0f}")

# ============================================================
# 2. PCA on Serious Games Only
# ============================================================
print("\n" + "=" * 70)
print("2. PCA ON SERIOUS GAMES ONLY")
print("=" * 70)
print("""
What latent dimensions differentiate Serious games from each other?
""")

scaler = StandardScaler()
X_serious_scaled = scaler.fit_transform(X_serious)

pca_serious = PCA()
pca_serious.fit(X_serious_scaled)

var_serious = pca_serious.explained_variance_ratio_
cumvar_serious = np.cumsum(var_serious)

print(f"\nVariance explained within Serious games:")
print(f"{'PC':<6} {'Var Ratio':>12} {'Cumulative':>12}")
print("-" * 32)
for i in range(min(5, len(var_serious))):
    print(f"PC{i+1:<4} {var_serious[i]*100:>11.1f}% {cumvar_serious[i]*100:>11.1f}%")

# Loadings
loadings_serious = pd.DataFrame(
    pca_serious.components_.T[:, :4],
    index=feature_cols,
    columns=['PC1', 'PC2', 'PC3', 'PC4']
)
loadings_serious.to_csv(output_dir / 'pca_within_serious_loadings.csv', encoding='utf-8-sig')
print("\nSaved: pca_within_serious_loadings.csv")

print("\nLoadings (first 4 PCs):")
print(loadings_serious.round(3).to_string())

# Scores
X_serious_pca = pca_serious.transform(X_serious_scaled)

# ============================================================
# 3. Complexity Profiles
# ============================================================
print("\n" + "=" * 70)
print("3. COMPLEXITY PROFILE CLUSTERING")
print("=" * 70)

complexity_vars = ['Mechanical Complexity', 'Educational Complexity', 'Narrative Complexity']
X_complexity = X[complexity_vars].copy()
complexity_scaled = StandardScaler().fit_transform(X_complexity)

km_complexity = KMeans(n_clusters=3, random_state=42, n_init=10)
complexity_clusters = km_complexity.fit_predict(complexity_scaled)

complexity_df = X_complexity.copy()
complexity_df['Game'] = game_names_clean
complexity_df['Serious?'] = y_clean.values
complexity_df['Complexity_Cluster'] = complexity_clusters
complexity_df.to_csv(output_dir / 'complexity_profiles.csv', index=False, encoding='utf-8-sig')
print("  Saved: complexity_profiles.csv")

print("\nComplexity-based Clusters:")
for c in range(3):
    mask_c = complexity_clusters == c
    n_in = mask_c.sum()
    n_ser = (y_clean.values[mask_c] == 1).sum()
    print(f"\n  Cluster {c}: {n_in} games ({n_ser} Serious, {n_in - n_ser} Non-Serious)")
    for col in complexity_vars:
        mean_val = X_complexity.values[mask_c, complexity_vars.index(col)].mean()
        print(f"    {col}: {mean_val:.2f}")

# ============================================================
# 4. Feature Interactions
# ============================================================
print("\n" + "=" * 70)
print("4. FEATURE INTERACTIONS")
print("=" * 70)
print("""
Correlation of interaction terms (X1 * X2) with Serious?
Identifies synergistic feature combinations.
""")

interaction_matrix = pd.DataFrame(index=feature_cols, columns=feature_cols)
for i, col1 in enumerate(feature_cols):
    for j, col2 in enumerate(feature_cols):
        if i <= j:
            interaction = X[col1].values * X[col2].values
            r, p = pointbiserialr(y_clean.values, interaction)
            interaction_matrix.loc[col1, col2] = r
            interaction_matrix.loc[col2, col1] = r

interaction_matrix = interaction_matrix.astype(float)
interaction_matrix.to_csv(output_dir / 'feature_interactions.csv', encoding='utf-8-sig')
print("  Saved: feature_interactions.csv")

# ============================================================
# Visualizations
# ============================================================
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

# Figure: Within-Serious variation
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# CV bar chart
ax = axes[0]
var_sorted = variation_df.sort_values('CV', ascending=True)
ax.barh(var_sorted['Variable'], var_sorted['CV'], color='steelblue', alpha=0.8, edgecolor='black')
ax.set_xlabel('Coefficient of Variation (SD/Mean)')
ax.set_title('Within-Serious Variation\n(Higher = more heterogeneous)', fontsize=11, fontweight='bold')

# PCA scatter
ax = axes[1]
ax.scatter(X_serious_pca[:, 0], X_serious_pca[:, 1], c='#E74C3C', alpha=0.7, s=80, edgecolors='black')
for i, name in enumerate(game_names_serious):
    ax.annotate(name, (X_serious_pca[i, 0], X_serious_pca[i, 1]), fontsize=7, alpha=0.8)
ax.set_xlabel(f'PC1 ({var_serious[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({var_serious[1]*100:.1f}%)')
ax.set_title('PCA Within Serious Games', fontsize=11, fontweight='bold')
ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(output_dir / '26_within_serious_variation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 26_within_serious_variation.png")

# Figure: Feature interactions heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(interaction_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-0.5, vmax=0.5, ax=ax, linewidths=0.5)
ax.set_title('Feature Interactions with Serious?\n(Correlation of X1*X2 with Serious)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '27_feature_interactions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 27_feature_interactions.png")

# Figure: Cumulative feature analysis
fig, ax = plt.subplots(figsize=(10, 6))

# Create "Serious Score"
high_threshold = 2
n_high_complexity = (X[complexity_vars] >= high_threshold).sum(axis=1)
n_low_mod = (X['Moddability'] == 0).astype(int)
n_single = (X['Multiplayer Type'] == 0).astype(int)
serious_score = n_high_complexity.values + n_low_mod.values + n_single.values

score_df = pd.DataFrame({'Serious_Score': serious_score, 'Serious?': y_clean.values})
score_df.to_csv(output_dir / 'cumulative_features.csv', index=False, encoding='utf-8-sig')
print("  Saved: cumulative_features.csv")

data_ns = score_df[score_df['Serious?'] == 0]['Serious_Score']
data_s = score_df[score_df['Serious?'] == 1]['Serious_Score']

parts = ax.violinplot([data_ns, data_s], positions=[0, 1], showmeans=True, showmedians=True)
colors = ['#4A90D9', '#E74C3C']
for pc, color in zip(parts['bodies'], colors):
    pc.set_facecolor(color)
    pc.set_alpha(0.7)

for i, (data, color) in enumerate(zip([data_ns, data_s], colors)):
    jitter = np.random.uniform(-0.1, 0.1, len(data))
    ax.scatter([i]*len(data) + jitter, data, color=color, alpha=0.5, s=40, edgecolors='black')

ax.set_xticks([0, 1])
ax.set_xticklabels(['Non-Serious', 'Serious'])
ax.set_ylabel('"Serious Score"\n(High Complexity + Low Mod + Singleplayer)')
ax.set_title('Cumulative Feature Score by Game Type', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '28_cumulative_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 28_cumulative_features.png")

print("\n" + "=" * 70)
print("WITHIN-GROUP ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nMost variable among Serious: {variation_df.iloc[0]['Variable']} (CV={variation_df.iloc[0]['CV']:.2f})")
print(f"Least variable among Serious: {variation_df.iloc[-1]['Variable']} (CV={variation_df.iloc[-1]['CV']:.2f})")
