"""
Clustering Analysis (K-Means & Hierarchical)
=============================================
This script performs clustering to find game typologies:
1. K-Means clustering with elbow method
2. Hierarchical clustering with dendrograms
3. Cluster profiles and compositions
4. Game-level cluster assignments with names

Run after analysis_pca.py for unsupervised grouping insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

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
print("CLUSTERING ANALYSIS")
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

# PCA for visualization
pca = PCA()
pca.fit(X_scaled)
X_pca = pca.transform(X_scaled)
var_ratio = pca.explained_variance_ratio_

# ============================================================
# K-Means Clustering
# ============================================================
print("\n" + "=" * 70)
print("PART 1: K-MEANS CLUSTERING")
print("=" * 70)
print("""
K-MEANS ALGORITHM:
1. Randomly place K cluster centers (centroids)
2. Assign each point to nearest centroid
3. Move centroids to center of assigned points
4. Repeat until convergence

Goal: Minimize within-cluster sum of squares (WCSS)
""")

# Elbow method
print("\n--- Finding Optimal K (Elbow Method) ---")
K_range = range(2, 10)
wcss = []
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

print(f"{'K':<4} {'WCSS':>12}")
print("-" * 18)
for k, w in zip(K_range, wcss):
    print(f"{k:<4} {w:>12.2f}")

# Figure: Elbow plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(K_range, wcss, 'bo-', markersize=10, linewidth=2)
ax.set_xlabel('Number of Clusters (K)', fontsize=12)
ax.set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
ax.set_title('K-Means Elbow Plot', fontsize=14, fontweight='bold')
ax.set_xticks(list(K_range))
ax.axvline(4, color='red', linestyle='--', alpha=0.7, label='K=4 (suggested)')
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / '10_kmeans_elbow.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 10_kmeans_elbow.png")

# Apply K-means with K=4
n_clusters = 4
print(f"\n--- Applying K-means (K={n_clusters}) ---")
km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters_km = km.fit_predict(X_scaled)

# Cluster centers
centers_original = scaler.inverse_transform(km.cluster_centers_)
cluster_centers_df = pd.DataFrame(centers_original, columns=feature_cols,
                                  index=[f'Cluster_{i}' for i in range(n_clusters)])
cluster_centers_df.to_csv(output_dir / 'kmeans_cluster_centers.csv', encoding='utf-8-sig')
print("  Saved: kmeans_cluster_centers.csv")

print("\nCluster Centers (original scale):")
print(cluster_centers_df.round(2).to_string())

# Cluster vs Serious crosstab
xtab = pd.crosstab(pd.Series(clusters_km, name='Cluster'), 
                   pd.Series(y_clean.values, name='Serious?'))
xtab.columns = ['Non-Serious', 'Serious']
xtab['Total'] = xtab.sum(axis=1)
xtab['% Serious'] = (xtab['Serious'] / xtab['Total'] * 100).round(1)
print("\nCluster vs Serious? Crosstab:")
print(xtab)
xtab.to_csv(output_dir / 'kmeans_cluster_serious_crosstab.csv', encoding='utf-8-sig')
print("  Saved: kmeans_cluster_serious_crosstab.csv")

# Game assignments
cluster_df = pd.DataFrame({
    'Game': game_names_clean,
    'Cluster': clusters_km,
    'Serious?': y_clean.values
})

# Add distance to center
distances = [np.linalg.norm(X_scaled[i] - km.cluster_centers_[clusters_km[i]]) for i in range(len(clusters_km))]
cluster_df['Dist_to_Center'] = distances

for col in feature_cols:
    cluster_df[col] = X[col].values

cluster_df.to_csv(output_dir / 'kmeans_game_assignments.csv', index=False, encoding='utf-8-sig')
print("  Saved: kmeans_game_assignments.csv")

# Figure: K-means clusters in PCA space
fig, ax = plt.subplots(figsize=(12, 9))
cmap = plt.cm.Set2
for c in range(n_clusters):
    mask_c = clusters_km == c
    ax.scatter(X_pca[mask_c, 0], X_pca[mask_c, 1], c=[cmap(c)], 
               label=f'Cluster {c} (n={mask_c.sum()})', alpha=0.7, s=80, edgecolors='black')

centers_pca = pca.transform(km.cluster_centers_)
ax.scatter(centers_pca[:, 0], centers_pca[:, 1], c='black', marker='X', 
           s=300, edgecolors='white', linewidths=2, label='Centroids', zorder=10)

ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=12)
ax.set_title(f'K-Means Clusters (K={n_clusters}) in PCA Space', fontsize=14, fontweight='bold')
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig(output_dir / '11_kmeans_clusters_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 11_kmeans_clusters_pca.png")

# Figure: Cluster profiles
fig, axes = plt.subplots(1, n_clusters, figsize=(16, 5))
for c in range(n_clusters):
    ax = axes[c]
    center = cluster_centers_df.iloc[c].values
    x_min, x_max = X.min().values, X.max().values
    center_norm = (center - x_min) / (x_max - x_min + 1e-10)
    
    ax.barh(range(len(feature_cols)), center_norm, color=cmap(c), alpha=0.8)
    ax.set_yticks(range(len(feature_cols)))
    ax.set_yticklabels(feature_cols if c == 0 else [''] * len(feature_cols), fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Normalized Value')
    
    n_in = (clusters_km == c).sum()
    n_ser = ((clusters_km == c) & (y_clean.values == 1)).sum()
    ax.set_title(f'Cluster {c}\n(n={n_in}, {n_ser} Serious)', fontsize=11, fontweight='bold')

plt.suptitle('K-Means Cluster Profiles', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '12_kmeans_cluster_profiles.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 12_kmeans_cluster_profiles.png")

# ============================================================
# Hierarchical Clustering
# ============================================================
print("\n" + "=" * 70)
print("PART 2: HIERARCHICAL CLUSTERING (WARD)")
print("=" * 70)
print("""
HIERARCHICAL CLUSTERING:
1. Start: Each game is its own cluster
2. Merge: Combine two closest clusters
3. Repeat until all in one cluster
4. Cut tree at desired level to get K clusters

Ward's method: Minimizes within-cluster variance when merging.
""")

Z = linkage(X_scaled, method='ward')

# Figure: Full dendrogram
fig, ax = plt.subplots(figsize=(16, 8))
dendrogram(Z, ax=ax, leaf_rotation=90, leaf_font_size=8, labels=game_names_clean, color_threshold=10)
ax.set_xlabel('Game', fontsize=12)
ax.set_ylabel('Distance (Ward)', fontsize=12)
ax.set_title("Hierarchical Clustering Dendrogram (Ward's Method)", fontsize=14, fontweight='bold')
ax.axhline(15, color='red', linestyle='--', alpha=0.7, label='Cut for K~4')
ax.legend()
plt.tight_layout()
plt.savefig(output_dir / '13_hierarchical_dendrogram_full.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 13_hierarchical_dendrogram_full.png")

# Figure: Truncated dendrogram
fig, ax = plt.subplots(figsize=(14, 7))
dendrogram(Z, ax=ax, truncate_mode='lastp', p=20, leaf_rotation=0, show_contracted=True)
ax.set_xlabel('Cluster (samples in parentheses)', fontsize=12)
ax.set_ylabel('Distance (Ward)', fontsize=12)
ax.set_title('Hierarchical Dendrogram (Truncated)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '14_hierarchical_dendrogram_truncated.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 14_hierarchical_dendrogram_truncated.png")

# Cut tree for K=4
clusters_h = fcluster(Z, t=n_clusters, criterion='maxclust') - 1

# Hierarchical cluster vs Serious
xtab_h = pd.crosstab(pd.Series(clusters_h, name='Cluster'), 
                     pd.Series(y_clean.values, name='Serious?'))
xtab_h.columns = ['Non-Serious', 'Serious']
xtab_h['Total'] = xtab_h.sum(axis=1)
xtab_h['% Serious'] = (xtab_h['Serious'] / xtab_h['Total'] * 100).round(1)
print("\nHierarchical Cluster vs Serious? Crosstab:")
print(xtab_h)
xtab_h.to_csv(output_dir / 'hierarchical_cluster_serious_crosstab.csv', encoding='utf-8-sig')
print("  Saved: hierarchical_cluster_serious_crosstab.csv")

# Figure: Hierarchical clusters in PCA space
fig, ax = plt.subplots(figsize=(12, 9))
for c in range(n_clusters):
    mask_c = clusters_h == c
    ax.scatter(X_pca[mask_c, 0], X_pca[mask_c, 1], c=[cmap(c)], 
               label=f'Cluster {c} (n={mask_c.sum()})', alpha=0.7, s=80, edgecolors='black')

ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel(f'PC1 ({var_ratio[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({var_ratio[1]*100:.1f}%)', fontsize=12)
ax.set_title(f'Hierarchical Clusters (Ward, K={n_clusters}) in PCA Space', fontsize=14, fontweight='bold')
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig(output_dir / '15_hierarchical_clusters_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 15_hierarchical_clusters_pca.png")

# ============================================================
# Cluster Compositions with Game Names
# ============================================================
print("\n" + "=" * 70)
print("CLUSTER COMPOSITIONS (GAME NAMES)")
print("=" * 70)

for c in range(n_clusters):
    cluster_games = cluster_df[cluster_df['Cluster'] == c].sort_values('Dist_to_Center')
    n_in = len(cluster_games)
    n_ser = (cluster_games['Serious?'] == 1).sum()
    
    print(f"\n=== CLUSTER {c} ({n_in} games, {n_ser} Serious) ===")
    print(f"Prototype: {cluster_games.iloc[0]['Game']}")
    print("Games:")
    for _, row in cluster_games.iterrows():
        label = "[S]" if row['Serious?'] == 1 else "[NS]"
        print(f"  {label} {row['Game']}")

print("\n" + "=" * 70)
print("CLUSTERING ANALYSIS COMPLETE")
print("=" * 70)
