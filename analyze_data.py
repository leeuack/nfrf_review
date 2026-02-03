"""
Systematic Review - Quantitative Analysis
Game Data Column Characteristics Analysis & Visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Style settings
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    plt.style.use('seaborn-whitegrid')
sns.set_palette("husl")

# Load data
df = pd.read_csv('precedent_game_review_V3_coded.csv', header=1)

# Remove first empty column
df = df.iloc[:, 1:]

print("=" * 60)
print("Basic Data Information")
print("=" * 60)
print(f"\nTotal games: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"\nColumn list:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

print("\n" + "=" * 60)
print("Data Types and Missing Values")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("Numeric Column Basic Statistics")
print("=" * 60)

# Identify numeric columns
numeric_cols = []
categorical_cols = []
mixed_cols = []

for col in df.columns:
    if col == 'Game Name':
        continue
    try:
        # Check if values contain commas
        has_comma = df[col].astype(str).str.contains(',').any()
        if has_comma:
            mixed_cols.append(col)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            if df[col].notna().sum() > 0:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
    except:
        categorical_cols.append(col)

print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols}")
print(f"Mixed-value columns ({len(mixed_cols)}): {mixed_cols}")

# Numeric column statistics
if numeric_cols:
    stats_df = df[numeric_cols].describe()
    print("\nBasic Statistics:")
    print(stats_df.round(2))

# Create output folder
output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# ============================================================
# 1. Distribution visualization for numeric variables
# ============================================================
print("\n\n" + "=" * 60)
print("Generating visualizations...")
print("=" * 60)

# Individual column distribution (histogram)
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols[:12]):
    ax = axes[idx]
    data = df[col].dropna()
    
    # Histogram
    counts, bins, patches = ax.hist(data, bins=max(int(data.max())+1, 5), 
                                     edgecolor='white', alpha=0.7, color=f'C{idx}')
    
    # Mean line
    mean_val = data.mean()
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
    
    ax.set_title(f'{col}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Value', fontsize=9)
    ax.set_ylabel('Frequency', fontsize=9)
    ax.legend(fontsize=8)
    
    # Statistics info
    std_val = data.std()
    ax.text(0.95, 0.95, f'SD={std_val:.2f}\nn={len(data)}', 
            transform=ax.transAxes, fontsize=8, verticalalignment='top',
            horizontalalignment='right', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Hide empty subplots
for idx in range(len(numeric_cols), len(axes)):
    axes[idx].set_visible(False)

plt.suptitle('Distribution by Column (Histogram)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '01_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  01_distributions.png saved")

# ============================================================
# 2. Box Plot - Distribution comparison
# ============================================================
fig, ax = plt.subplots(figsize=(14, 6))

# Use original values without normalization
data_for_box = df[numeric_cols].dropna(axis=0, how='all')
bp = ax.boxplot([data_for_box[col].dropna() for col in numeric_cols],
                labels=numeric_cols, patch_artist=True)

colors = plt.cm.tab10(np.linspace(0, 1, len(numeric_cols)))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
ax.set_ylabel('Value')
ax.set_title('Distribution Comparison by Column (Box Plot)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '02_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  02_boxplots.png saved")

# ============================================================
# 3. Serious Game vs Non-Serious Comparison
# ============================================================
if 'Serious?' in df.columns:
    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    axes = axes.flatten()
    
    complexity_cols = ['Mechanical Complexity', 'Educational Complexity', 
                       'Narrative Complexity', 'Multiplayer Type', 
                       'Multiplayer functionality', 'Moddability',
                       'Educ. Game Type', 'Scale']
    
    available_cols = [col for col in complexity_cols if col in numeric_cols]
    
    for idx, col in enumerate(available_cols[:8]):
        ax = axes[idx]
        
        serious_data = df[df['Serious?'] == 1][col].dropna()
        nonseri_data = df[df['Serious?'] == 0][col].dropna()
        
        x = np.arange(2)
        width = 0.6
        
        means = [nonseri_data.mean(), serious_data.mean()]
        stds = [nonseri_data.std(), serious_data.std()]
        
        bars = ax.bar(x, means, width, yerr=stds, capsize=5, 
                      color=['#4A90D9', '#E74C3C'], alpha=0.8)
        
        ax.set_xticks(x)
        ax.set_xticklabels(['Non-Serious', 'Serious'])
        ax.set_ylabel('Mean +/- SD')
        ax.set_title(col, fontsize=11, fontweight='bold')
        
        # Display values
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{mean:.2f}', ha='center', va='bottom', fontsize=9)
    
    for idx in range(len(available_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Serious vs Non-Serious Game Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / '03_serious_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  03_serious_comparison.png saved")

# ============================================================
# 4. Correlation Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(12, 10))

corr_matrix = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
            cmap='RdBu_r', center=0, square=True,
            linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={'size': 9})

ax.set_title('Correlation Matrix Between Columns', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(output_dir / '04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  04_correlation_heatmap.png saved")

# ============================================================
# 5. Mixed-value Column Analysis (Platform, Graphical Style, etc.)
# ============================================================
if mixed_cols:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(mixed_cols[:4]):
        ax = axes[idx]
        
        # Expand all values and calculate frequency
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
        
        # Frequency calculation
        from collections import Counter
        value_counts = Counter(all_values)
        
        # Sort
        sorted_items = sorted(value_counts.items(), key=lambda x: (isinstance(x[0], str), x[0]))
        labels = [str(item[0]) for item in sorted_items]
        counts = [item[1] for item in sorted_items]
        
        bars = ax.bar(range(len(labels)), counts, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(labels))))
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45 if len(labels) > 10 else 0)
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{col} (Multi-value Analysis)', fontsize=11, fontweight='bold')
        
        # Display frequency
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=8)
    
    for idx in range(len(mixed_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Multi-value Column Distribution', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / '05_mixed_columns.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  05_mixed_columns.png saved")

# ============================================================
# 6. Complexity Variables Relationship (Scatter Matrix)
# ============================================================
complexity_vars = ['Mechanical Complexity', 'Educational Complexity', 'Narrative Complexity']
complexity_vars = [v for v in complexity_vars if v in numeric_cols]

if len(complexity_vars) >= 2:
    fig = plt.figure(figsize=(10, 10))
    
    # Pairplot style
    from pandas.plotting import scatter_matrix
    scatter_matrix(df[complexity_vars], figsize=(10, 10), diagonal='hist',
                   alpha=0.7, marker='o', s=50, c=df['Serious?'].map({0: '#4A90D9', 1: '#E74C3C'}))
    
    plt.suptitle('Complexity Variables Relationship\n(Blue: Non-Serious, Red: Serious)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / '06_complexity_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  06_complexity_scatter.png saved")

# ============================================================
# 7. Save Summary Statistics Table
# ============================================================
summary_stats = pd.DataFrame({
    'Count': df[numeric_cols].count(),
    'Mean': df[numeric_cols].mean(),
    'Std': df[numeric_cols].std(),
    'Min': df[numeric_cols].min(),
    '25%': df[numeric_cols].quantile(0.25),
    'Median': df[numeric_cols].median(),
    '75%': df[numeric_cols].quantile(0.75),
    'Max': df[numeric_cols].max(),
    'Variance': df[numeric_cols].var()
}).round(3)

summary_stats.to_csv(output_dir / 'summary_statistics.csv', encoding='utf-8-sig')
print("  summary_statistics.csv saved")

# ============================================================
# 8. Serious vs Non-Serious Comparison Statistics
# ============================================================
if 'Serious?' in df.columns:
    comparison_data = []
    for col in numeric_cols:
        if col == 'Serious?':
            continue
        serious = df[df['Serious?'] == 1][col]
        nonseri = df[df['Serious?'] == 0][col]
        
        comparison_data.append({
            'Variable': col,
            'Non-Serious_Mean': nonseri.mean(),
            'Non-Serious_Std': nonseri.std(),
            'Non-Serious_N': nonseri.count(),
            'Serious_Mean': serious.mean(),
            'Serious_Std': serious.std(),
            'Serious_N': serious.count(),
            'Diff': serious.mean() - nonseri.mean()
        })
    
    comparison_df = pd.DataFrame(comparison_data).round(3)
    comparison_df.to_csv(output_dir / 'serious_comparison_stats.csv', index=False, encoding='utf-8-sig')
    print("  serious_comparison_stats.csv saved")

print("\n" + "=" * 60)
print("Analysis Complete!")
print("=" * 60)
print(f"\nOutput folder: {output_dir.absolute()}")
print("\nGenerated files:")
for f in output_dir.iterdir():
    print(f"  - {f.name}")

# ============================================================
# Final Summary Output
# ============================================================
print("\n" + "=" * 60)
print("Data Summary")
print("=" * 60)
print(f"\nTotal games: {len(df)}")
if 'Serious?' in df.columns:
    serious_count = df['Serious?'].sum()
    print(f"  - Serious Games: {int(serious_count)}")
    print(f"  - Non-Serious Games: {len(df) - int(serious_count)}")

print(f"\nKey Variable Means:")
for col in ['Mechanical Complexity', 'Educational Complexity', 'Narrative Complexity']:
    if col in numeric_cols:
        print(f"  - {col}: {df[col].mean():.2f} (+/-{df[col].std():.2f})")
