"""
Statistical Tests (Effect Sizes, Mann-Whitney, Bootstrap)
==========================================================
This script performs rigorous statistical comparisons:
1. Descriptive statistics by group
2. Cohen's d effect sizes
3. Mann-Whitney U tests (non-parametric)
4. Bootstrap confidence intervals
5. Distribution visualizations

Run for quantitative Serious vs Non-Serious comparisons.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler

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
print("STATISTICAL TESTS: SERIOUS VS NON-SERIOUS")
print("=" * 70)

df = pd.read_csv('precedent_game_review_V3_coded.csv', header=1)
if df.columns[0] == '' or pd.isna(df.columns[0]) or 'Unnamed' in str(df.columns[0]):
    df = df.iloc[:, 1:]

first_col = df.columns[0]
if first_col != 'Game Name':
    df = df.rename(columns={first_col: 'Game Name'})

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

# Split by group
serious_mask = y_clean == 1
nonserious_mask = y_clean == 0
X_serious = X[serious_mask]
X_nonserious = X[nonserious_mask]

n_serious = serious_mask.sum()
n_nonserious = nonserious_mask.sum()
print(f"\nDataset: {len(X)} games ({n_serious} Serious, {n_nonserious} Non-Serious)")

# ============================================================
# 1. Descriptive Statistics by Group
# ============================================================
print("\n" + "=" * 70)
print("1. DESCRIPTIVE STATISTICS BY GROUP")
print("=" * 70)

desc_stats = []
for col in feature_cols:
    s_vals = X_serious[col]
    ns_vals = X_nonserious[col]
    
    desc_stats.append({
        'Variable': col,
        'NonSerious_N': len(ns_vals),
        'NonSerious_Mean': ns_vals.mean(),
        'NonSerious_Median': ns_vals.median(),
        'NonSerious_SD': ns_vals.std(),
        'Serious_N': len(s_vals),
        'Serious_Mean': s_vals.mean(),
        'Serious_Median': s_vals.median(),
        'Serious_SD': s_vals.std(),
        'Diff_Mean': s_vals.mean() - ns_vals.mean()
    })

desc_df = pd.DataFrame(desc_stats).round(3)
desc_df.to_csv(output_dir / 'descriptive_stats_by_group.csv', index=False, encoding='utf-8-sig')
print("  Saved: descriptive_stats_by_group.csv")

print(f"\n{'Variable':<25} {'NS Mean':>8} {'S Mean':>8} {'Diff':>8}")
print("-" * 55)
for _, row in desc_df.iterrows():
    diff = f"+{row['Diff_Mean']:.2f}" if row['Diff_Mean'] > 0 else f"{row['Diff_Mean']:.2f}"
    print(f"{row['Variable']:<25} {row['NonSerious_Mean']:>8.2f} {row['Serious_Mean']:>8.2f} {diff:>8}")

# ============================================================
# 2. Effect Size Analysis (Cohen's d)
# ============================================================
print("\n" + "=" * 70)
print("2. EFFECT SIZE ANALYSIS (COHEN'S d)")
print("=" * 70)
print("""
Cohen's d = (M1 - M2) / pooled_SD
Interpretation:
  |d| < 0.2: negligible
  |d| 0.2-0.5: small
  |d| 0.5-0.8: medium
  |d| > 0.8: LARGE
""")

effect_results = []
for col in feature_cols:
    s_vals = X_serious[col].values
    ns_vals = X_nonserious[col].values
    
    # Cohen's d
    pooled_std = np.sqrt(((len(ns_vals)-1)*ns_vals.std()**2 + (len(s_vals)-1)*s_vals.std()**2) / 
                         (len(ns_vals) + len(s_vals) - 2))
    cohens_d = (s_vals.mean() - ns_vals.mean()) / pooled_std if pooled_std > 0 else 0
    
    # Mann-Whitney U
    u_stat, p_value = stats.mannwhitneyu(s_vals, ns_vals, alternative='two-sided')
    
    # Rank-biserial r
    n1, n2 = len(s_vals), len(ns_vals)
    r_rankbiserial = 1 - (2 * u_stat) / (n1 * n2)
    
    # Interpretation
    d_abs = abs(cohens_d)
    if d_abs < 0.2: d_interp = 'negligible'
    elif d_abs < 0.5: d_interp = 'small'
    elif d_abs < 0.8: d_interp = 'medium'
    else: d_interp = 'LARGE'
    
    effect_results.append({
        'Variable': col, 'Cohens_d': cohens_d, 'd_Interpretation': d_interp,
        'Mann_Whitney_U': u_stat, 'p_value': p_value, 'Rank_Biserial_r': r_rankbiserial,
        'Significant_0.05': p_value < 0.05, 'Significant_0.01': p_value < 0.01
    })

effect_df = pd.DataFrame(effect_results).round(4).sort_values('p_value')
effect_df.to_csv(output_dir / 'effect_sizes_mann_whitney.csv', index=False, encoding='utf-8-sig')
print("  Saved: effect_sizes_mann_whitney.csv")

print(f"\n{'Variable':<25} {'Cohen d':>9} {'Interp':>10} {'p-value':>10} {'Sig?':>6}")
print("-" * 65)
for _, row in effect_df.iterrows():
    sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
    print(f"{row['Variable']:<25} {row['Cohens_d']:>9.2f} {row['d_Interpretation']:>10} {row['p_value']:>10.4f} {sig:>6}")

# ============================================================
# 3. Bootstrap Confidence Intervals
# ============================================================
print("\n" + "=" * 70)
print("3. BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 70)
print("""
Bootstrap: Resample data 5000 times to estimate uncertainty.
95% CI = 2.5th and 97.5th percentiles of bootstrap distribution.
If CI doesn't include 0, difference is significant.
""")

n_bootstrap = 5000
bootstrap_results = []

for col in feature_cols:
    s_vals = X_serious[col].dropna().values
    ns_vals = X_nonserious[col].dropna().values
    
    obs_diff = s_vals.mean() - ns_vals.mean()
    
    boot_diffs = []
    for _ in range(n_bootstrap):
        s_sample = np.random.choice(s_vals, size=len(s_vals), replace=True)
        n_sample = np.random.choice(ns_vals, size=len(ns_vals), replace=True)
        boot_diffs.append(s_sample.mean() - n_sample.mean())
    
    boot_diffs = np.array(boot_diffs)
    ci_lower = np.percentile(boot_diffs, 2.5)
    ci_upper = np.percentile(boot_diffs, 97.5)
    significant = not (ci_lower <= 0 <= ci_upper)
    
    bootstrap_results.append({
        'Variable': col, 'Observed_Diff': obs_diff,
        'CI_Lower': ci_lower, 'CI_Upper': ci_upper,
        'CI_Width': ci_upper - ci_lower, 'Significant': significant
    })

boot_df = pd.DataFrame(bootstrap_results).round(4)
boot_df.to_csv(output_dir / 'bootstrap_confidence_intervals.csv', index=False, encoding='utf-8-sig')
print("  Saved: bootstrap_confidence_intervals.csv")

print(f"\n{'Variable':<25} {'Diff':>8} {'95% CI':>20} {'Sig?':>6}")
print("-" * 65)
for _, row in boot_df.iterrows():
    sig = '*' if row['Significant'] else ''
    print(f"{row['Variable']:<25} {row['Observed_Diff']:>8.2f} [{row['CI_Lower']:>7.2f}, {row['CI_Upper']:>7.2f}] {sig:>6}")

# ============================================================
# Visualizations
# ============================================================
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

# Figure: Violin plots for complexity variables
complexity_vars = ['Mechanical Complexity', 'Educational Complexity', 'Narrative Complexity']
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, col in enumerate(complexity_vars):
    ax = axes[idx]
    data_to_plot = [X_nonserious[col].values, X_serious[col].values]
    parts = ax.violinplot(data_to_plot, positions=[0, 1], showmeans=True, showmedians=True)
    
    colors = ['#4A90D9', '#E74C3C']
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    
    for i, (data, color) in enumerate(zip(data_to_plot, colors)):
        jitter = np.random.uniform(-0.1, 0.1, len(data))
        ax.scatter([i]*len(data) + jitter, data, color=color, alpha=0.5, s=30, edgecolors='black')
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Non-Serious', 'Serious'])
    ax.set_ylabel(col)
    ax.set_title(col, fontsize=12, fontweight='bold')
    
    row = effect_df[effect_df['Variable'] == col].iloc[0]
    sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else 'ns'
    ax.text(0.5, 0.95, f"d={row['Cohens_d']:.2f}\np={row['p_value']:.4f} {sig}",
            transform=ax.transAxes, ha='center', va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.suptitle('Complexity Variables: Serious vs Non-Serious', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '16_complexity_violin_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 16_complexity_violin_plots.png")

# Figure: All variables comparison
fig, axes = plt.subplots(2, 5, figsize=(18, 10))
axes = axes.flatten()

for idx, col in enumerate(feature_cols):
    ax = axes[idx]
    ns_mean, s_mean = X_nonserious[col].mean(), X_serious[col].mean()
    ns_std, s_std = X_nonserious[col].std(), X_serious[col].std()
    
    bars = ax.bar([0, 1], [ns_mean, s_mean], yerr=[ns_std, s_std], 
                  color=['#4A90D9', '#E74C3C'], alpha=0.8, capsize=5, edgecolor='black')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['NS', 'S'])
    ax.set_ylabel('Mean +/- SD')
    
    row = effect_df[effect_df['Variable'] == col].iloc[0]
    sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
    ax.set_title(f'{col}\nd={row["Cohens_d"]:.2f} {sig}', fontsize=10, fontweight='bold')

axes[-1].set_visible(False)
plt.suptitle('All Variables: Serious vs Non-Serious', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '17_all_variables_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 17_all_variables_comparison.png")

# Figure: Bootstrap CI Forest Plot
fig, ax = plt.subplots(figsize=(10, 7))
boot_sorted = boot_df.sort_values('Observed_Diff')
y_pos = np.arange(len(boot_sorted))

ax.errorbar(boot_sorted['Observed_Diff'], y_pos,
            xerr=[boot_sorted['Observed_Diff'] - boot_sorted['CI_Lower'],
                  boot_sorted['CI_Upper'] - boot_sorted['Observed_Diff']],
            fmt='o', capsize=5, color='steelblue', markersize=8, elinewidth=2)

for i, (idx, row) in enumerate(boot_sorted.iterrows()):
    color = '#2ECC71' if row['Significant'] else '#95A5A6'
    ax.plot(row['Observed_Diff'], i, 'o', markersize=10, color=color, zorder=10)

ax.axvline(0, color='red', linestyle='--', linewidth=2)
ax.set_yticks(y_pos)
ax.set_yticklabels(boot_sorted['Variable'])
ax.set_xlabel('Difference (Serious - Non-Serious)')
ax.set_title('Bootstrap 95% Confidence Intervals\n(Green = significant)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '18_bootstrap_ci.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 18_bootstrap_ci.png")

# Figure: Ordinal distributions
ordinal_vars = ['Mechanical Complexity', 'Educational Complexity', 'Narrative Complexity', 'Moddability']
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for idx, col in enumerate(ordinal_vars):
    ax = axes[idx]
    levels = sorted(df[col].dropna().unique())
    
    ns_counts, s_counts = [], []
    for level in levels:
        ns_counts.append(((y_clean == 0) & (X[col] == level)).sum())
        s_counts.append(((y_clean == 1) & (X[col] == level)).sum())
    
    ns_props = [c / sum(ns_counts) * 100 for c in ns_counts]
    s_props = [c / sum(s_counts) * 100 for c in s_counts]
    
    x = np.arange(len(levels))
    width = 0.35
    ax.bar(x - width/2, ns_props, width, label='Non-Serious', color='#4A90D9', alpha=0.8)
    ax.bar(x + width/2, s_props, width, label='Serious', color='#E74C3C', alpha=0.8)
    ax.set_xlabel(f'{col} Level')
    ax.set_ylabel('Percentage')
    ax.set_xticks(x)
    ax.set_xticklabels([int(l) for l in levels])
    ax.legend()
    ax.set_title(col, fontsize=11, fontweight='bold')

plt.suptitle('Ordinal Variable Distributions by Game Type', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '19_ordinal_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 19_ordinal_distributions.png")

print("\n" + "=" * 70)
print("STATISTICAL TESTS COMPLETE")
print("=" * 70)
print(f"\nSignificant variables (p < 0.05): {sum(effect_df['Significant_0.05'])}")
print(f"Large effect sizes (|d| > 0.8): {sum(effect_df['d_Interpretation'] == 'LARGE')}")
