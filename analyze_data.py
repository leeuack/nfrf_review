"""
Basic Descriptive Statistics and Visualizations
================================================
This script performs fundamental data exploration:
1. Variable distributions (histograms)
2. Box plots for all numeric variables
3. Serious vs Non-Serious comparison
4. Correlation matrix
5. Multi-value column distributions

Run this first to understand the basic data structure.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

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
print("=" * 60)
print("BASIC DATA EXPLORATION")
print("=" * 60)

df = pd.read_csv('precedent_game_review_V3_coded.csv', header=1)

# Handle column structure
if df.columns[0] == '' or pd.isna(df.columns[0]) or 'Unnamed' in str(df.columns[0]):
    df = df.iloc[:, 1:]

# Store game names
first_col = df.columns[0]
if first_col != 'Game Name':
    df = df.rename(columns={first_col: 'Game Name'})

print(f"\nTotal games: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"\nColumn list:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

# ============================================================
# Identify Column Types
# ============================================================
print("\n" + "=" * 60)
print("COLUMN TYPE IDENTIFICATION")
print("=" * 60)

numeric_cols = []
mixed_cols = []

for col in df.columns:
    if col == 'Game Name':
        continue
    try:
        has_comma = df[col].astype(str).str.contains(',').any()
        if has_comma:
            mixed_cols.append(col)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            if df[col].notna().sum() > 0:
                numeric_cols.append(col)
    except Exception:
        pass

print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols}")
print(f"Multi-value columns ({len(mixed_cols)}): {mixed_cols}")

# ============================================================
# 1. Variable Distributions (Histograms)
# ============================================================
print("\n" + "=" * 60)
print("1. VARIABLE DISTRIBUTIONS")
print("=" * 60)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols[:12]):
    ax = axes[idx]
    data = df[col].dropna()
    
    counts, bins, patches = ax.hist(data, bins=max(int(data.max())+1, 5), 
                                     edgecolor='white', alpha=0.7, color=f'C{idx}')
    
    mean_val = data.mean()
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
    
    ax.set_title(f'{col}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=8)
    
    std_val = data.std()
    ax.text(0.95, 0.95, f'SD={std_val:.2f}\nn={len(data)}', 
            transform=ax.transAxes, fontsize=8, verticalalignment='top',
            horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

for idx in range(len(numeric_cols), len(axes)):
    axes[idx].set_visible(False)

plt.suptitle('Variable Distributions (Histograms)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '01_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 01_distributions.png")

# ============================================================
# 2. Box Plots
# ============================================================
print("\n" + "=" * 60)
print("2. BOX PLOTS")
print("=" * 60)

fig, ax = plt.subplots(figsize=(14, 6))

data_for_box = df[numeric_cols].dropna(axis=0, how='all')
bp = ax.boxplot([data_for_box[col].dropna() for col in numeric_cols],
                labels=numeric_cols, patch_artist=True)

colors = plt.cm.tab10(np.linspace(0, 1, len(numeric_cols)))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
ax.set_ylabel('Value')
ax.set_title('Distribution Comparison (Box Plots)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '02_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 02_boxplots.png")

# ============================================================
# 3. Serious vs Non-Serious Comparison
# ============================================================
print("\n" + "=" * 60)
print("3. SERIOUS VS NON-SERIOUS COMPARISON")
print("=" * 60)

if 'Serious?' in df.columns:
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()
    
    compare_cols = [col for col in numeric_cols if col != 'Serious?'][:8]
    
    for idx, col in enumerate(compare_cols):
        ax = axes[idx]
        
        serious_data = df[df['Serious?'] == 1][col].dropna()
        nonseri_data = df[df['Serious?'] == 0][col].dropna()
        
        x = np.arange(2)
        width = 0.6
        
        means = [nonseri_data.mean(), serious_data.mean()]
        stds = [nonseri_data.std(), serious_data.std()]
        
        bars = ax.bar(x, means, width, yerr=stds, capsize=5, 
                      color=['#4A90D9', '#E74C3C'], alpha=0.8, edgecolor='black')
        
        ax.set_xticks(x)
        ax.set_xticklabels(['Non-Serious', 'Serious'])
        ax.set_ylabel('Mean +/- SD')
        ax.set_title(col, fontsize=11, fontweight='bold')
        
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{mean:.2f}', ha='center', va='bottom', fontsize=9)
    
    for idx in range(len(compare_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Serious vs Non-Serious Game Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / '03_serious_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 03_serious_comparison.png")

# ============================================================
# 4. Correlation Matrix
# ============================================================
print("\n" + "=" * 60)
print("4. CORRELATION MATRIX")
print("=" * 60)

fig, ax = plt.subplots(figsize=(12, 10))

corr_matrix = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
            cmap='RdBu_r', center=0, square=True,
            linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={'size': 9})

ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_correlation_heatmap.png")

# ============================================================
# 5. Multi-Value Column Distribution
# ============================================================
print("\n" + "=" * 60)
print("5. MULTI-VALUE COLUMN DISTRIBUTIONS")
print("=" * 60)

if mixed_cols:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(mixed_cols[:4]):
        ax = axes[idx]
        
        all_values = []
        for val in df[col].dropna():
            vals = str(val).split(',')
            for v in vals:
                v = v.strip()
                if v:
                    try:
                        all_values.append(int(float(v)))
                    except:
                        all_values.append(v)
        
        value_counts = Counter(all_values)
        sorted_items = sorted(value_counts.items(), key=lambda x: (isinstance(x[0], str), x[0]))
        labels = [str(item[0]) for item in sorted_items]
        counts = [item[1] for item in sorted_items]
        
        bars = ax.bar(range(len(labels)), counts, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(labels))))
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45 if len(labels) > 10 else 0)
        ax.set_xlabel('Value Code')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{col}', fontsize=11, fontweight='bold')
        
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=8)
    
    for idx in range(len(mixed_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Multi-Value Column Distributions', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / '05_mixed_columns.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 05_mixed_columns.png")

# ============================================================
# 6. Save Summary Statistics
# ============================================================
print("\n" + "=" * 60)
print("6. SUMMARY STATISTICS")
print("=" * 60)

summary_stats = pd.DataFrame({
    'Count': df[numeric_cols].count(),
    'Mean': df[numeric_cols].mean(),
    'Std': df[numeric_cols].std(),
    'Min': df[numeric_cols].min(),
    '25%': df[numeric_cols].quantile(0.25),
    'Median': df[numeric_cols].median(),
    '75%': df[numeric_cols].quantile(0.75),
    'Max': df[numeric_cols].max()
}).round(3)

summary_stats.to_csv(output_dir / 'summary_statistics.csv', encoding='utf-8-sig')
print("  Saved: summary_statistics.csv")

# Serious vs Non-Serious comparison stats
if 'Serious?' in df.columns:
    comparison_data = []
    for col in numeric_cols:
        if col == 'Serious?':
            continue
        serious = df[df['Serious?'] == 1][col]
        nonseri = df[df['Serious?'] == 0][col]
        
        comparison_data.append({
            'Variable': col,
            'NonSerious_Mean': nonseri.mean(),
            'NonSerious_Std': nonseri.std(),
            'NonSerious_N': nonseri.count(),
            'Serious_Mean': serious.mean(),
            'Serious_Std': serious.std(),
            'Serious_N': serious.count(),
            'Diff': serious.mean() - nonseri.mean()
        })
    
    comparison_df = pd.DataFrame(comparison_data).round(3)
    comparison_df.to_csv(output_dir / 'serious_comparison_stats.csv', index=False, encoding='utf-8-sig')
    print("  Saved: serious_comparison_stats.csv")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("BASIC ANALYSIS COMPLETE")
print("=" * 60)
print(f"\nTotal games: {len(df)}")
if 'Serious?' in df.columns:
    serious_count = df['Serious?'].sum()
    print(f"  - Serious Games: {int(serious_count)}")
    print(f"  - Non-Serious Games: {len(df) - int(serious_count)}")

print(f"\nGenerated files:")
for f in sorted(output_dir.iterdir()):
    print(f"  - {f.name}")
