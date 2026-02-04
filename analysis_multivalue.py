"""
Multi-Value Variable Analysis (Platform, Engine, Style)
========================================================
This script analyzes multi-select columns:
1. Platform associations with Serious
2. Game Engine associations with Serious
3. Graphical Style associations with Serious
4. Platform combination patterns
5. Chi-square tests for each category

Run for insights on multi-select categorical variables.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from scipy import stats

# ============================================================
# Setup
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# Code mappings from code_guide.csv
platform_codes = {0: 'PC', 1: 'Xbox', 2: 'PS', 3: 'Switch', 4: 'Mobile', 5: 'Web', 6: 'Physical'}
engine_codes = {0: 'Unknown', 1: 'Unity', 2: 'Unreal', 3: 'Custom', 4: 'Proprietary', 
                5: 'Godot', 6: 'Haxe', 7: 'Liquid', 8: 'Love', 9: 'MonoGame', 
                10: 'OGRE', 11: 'Physical', 12: 'PixiJS', 13: 'SDL', 14: 'Source', 15: 'XNA'}
style_codes = {0: 'Abstract', 1: 'Cartoon', 2: 'Interface', 3: 'Pixel', 4: 'Realistic'}

# ============================================================
# Load Data
# ============================================================
print("=" * 70)
print("MULTI-VALUE VARIABLE ANALYSIS")
print("=" * 70)

df = pd.read_csv('precedent_game_review_V3_coded.csv', header=1)
if df.columns[0] == '' or pd.isna(df.columns[0]) or 'Unnamed' in str(df.columns[0]):
    df = df.iloc[:, 1:]

first_col = df.columns[0]
if first_col != 'Game Name':
    df = df.rename(columns={first_col: 'Game Name'})

# Convert Serious? to numeric
df['Serious?'] = pd.to_numeric(df['Serious?'], errors='coerce')

n_serious = (df['Serious?'] == 1).sum()
n_nonserious = (df['Serious?'] == 0).sum()
n_total = n_serious + n_nonserious
overall_pct_serious = n_serious / n_total * 100

print(f"\nDataset: {n_total} games ({n_serious} Serious, {n_nonserious} Non-Serious)")
print(f"Overall % Serious: {overall_pct_serious:.1f}%")

# ============================================================
# Helper Function
# ============================================================
def parse_multivalue(series, code_map):
    """Parse comma-separated values and create binary indicator dataframe."""
    result = pd.DataFrame(0, index=series.index, columns=list(code_map.values()))
    for idx, val in series.items():
        if pd.isna(val):
            continue
        codes = str(val).split(',')
        for code in codes:
            code = code.strip()
            try:
                code_int = int(float(code))
                if code_int in code_map:
                    result.loc[idx, code_map[code_int]] = 1
            except:
                pass
    return result

# ============================================================
# Parse Multi-Value Columns
# ============================================================
print("\n" + "=" * 70)
print("PARSING MULTI-VALUE COLUMNS")
print("=" * 70)

platform_df = parse_multivalue(df['Platform'], platform_codes)
engine_df = parse_multivalue(df['Game Engine'], engine_codes)
style_df = parse_multivalue(df['Graphical Style'], style_codes)

platform_df['Serious?'] = df['Serious?'].values
engine_df['Serious?'] = df['Serious?'].values
style_df['Serious?'] = df['Serious?'].values

# Filter to valid rows
platform_df = platform_df[platform_df['Serious?'].notna()]
engine_df = engine_df[engine_df['Serious?'].notna()]
style_df = style_df[style_df['Serious?'].notna()]

print(f"Platform columns: {list(platform_codes.values())}")
print(f"Engine columns: {list(engine_codes.values())}")
print(f"Style columns: {list(style_codes.values())}")

# ============================================================
# Chi-Square Tests
# ============================================================
print("\n" + "=" * 70)
print("CHI-SQUARE TESTS")
print("=" * 70)
print("""
Chi-square tests whether the proportion of Serious games
differs significantly for games with/without each platform/engine/style.
""")

chi_results = []

# Platform
print("\n--- Platform x Serious ---")
for col in platform_codes.values():
    if platform_df[col].sum() >= 5:
        contingency = pd.crosstab(platform_df[col], platform_df['Serious?'])
        if contingency.shape == (2, 2):
            chi2, p, dof, expected = stats.chi2_contingency(contingency)
            n_with = platform_df[col].sum()
            n_serious_with = ((platform_df[col] == 1) & (platform_df['Serious?'] == 1)).sum()
            pct_serious = n_serious_with / n_with * 100 if n_with > 0 else 0
            chi_results.append({
                'Category': 'Platform', 'Value': col, 'N_Games': n_with,
                'N_Serious': n_serious_with, 'Pct_Serious': pct_serious,
                'Chi2': chi2, 'p_value': p, 'Significant': p < 0.05
            })

# Engine
print("\n--- Game Engine x Serious ---")
for col in engine_codes.values():
    if engine_df[col].sum() >= 3:
        contingency = pd.crosstab(engine_df[col], engine_df['Serious?'])
        if contingency.shape == (2, 2):
            chi2, p, dof, expected = stats.chi2_contingency(contingency)
            n_with = engine_df[col].sum()
            n_serious_with = ((engine_df[col] == 1) & (engine_df['Serious?'] == 1)).sum()
            pct_serious = n_serious_with / n_with * 100 if n_with > 0 else 0
            chi_results.append({
                'Category': 'Engine', 'Value': col, 'N_Games': n_with,
                'N_Serious': n_serious_with, 'Pct_Serious': pct_serious,
                'Chi2': chi2, 'p_value': p, 'Significant': p < 0.05
            })

# Style
print("\n--- Graphical Style x Serious ---")
for col in style_codes.values():
    if style_df[col].sum() >= 3:
        contingency = pd.crosstab(style_df[col], style_df['Serious?'])
        if contingency.shape == (2, 2):
            chi2, p, dof, expected = stats.chi2_contingency(contingency)
            n_with = style_df[col].sum()
            n_serious_with = ((style_df[col] == 1) & (style_df['Serious?'] == 1)).sum()
            pct_serious = n_serious_with / n_with * 100 if n_with > 0 else 0
            chi_results.append({
                'Category': 'Style', 'Value': col, 'N_Games': n_with,
                'N_Serious': n_serious_with, 'Pct_Serious': pct_serious,
                'Chi2': chi2, 'p_value': p, 'Significant': p < 0.05
            })

chi_df = pd.DataFrame(chi_results).round(4).sort_values('p_value')
chi_df.to_csv(output_dir / 'multivalue_chi_square.csv', index=False, encoding='utf-8-sig')
print("\nSaved: multivalue_chi_square.csv")

print(f"\n{'Category':<10} {'Value':<12} {'N':>5} {'%Serious':>10} {'Chi2':>8} {'p':>8} {'Sig?':>6}")
print("-" * 65)
for _, row in chi_df.iterrows():
    sig = '*' if row['Significant'] else ''
    print(f"{row['Category']:<10} {row['Value']:<12} {row['N_Games']:>5.0f} {row['Pct_Serious']:>9.1f}% {row['Chi2']:>8.2f} {row['p_value']:>8.4f} {sig:>6}")

# ============================================================
# Platform Combinations
# ============================================================
print("\n" + "=" * 70)
print("PLATFORM COMBINATION PATTERNS")
print("=" * 70)

platform_combos = []
for idx, row in df.iterrows():
    if pd.notna(row['Platform']) and pd.notna(row['Serious?']):
        platforms = sorted([platform_codes.get(int(float(p.strip())), '?') 
                           for p in str(row['Platform']).split(',') if p.strip()])
        combo = ' + '.join(platforms)
        platform_combos.append({
            'Game': row['Game Name'],
            'Platforms': combo,
            'N_Platforms': len(platforms),
            'Serious?': row['Serious?']
        })

combo_df = pd.DataFrame(platform_combos)

# Aggregate by combination
combo_counts = combo_df.groupby('Platforms').agg({
    'Game': 'count',
    'Serious?': 'sum'
}).rename(columns={'Game': 'N_Games', 'Serious?': 'N_Serious'})
combo_counts['Pct_Serious'] = (combo_counts['N_Serious'] / combo_counts['N_Games'] * 100).round(1)
combo_counts = combo_counts.sort_values('N_Games', ascending=False)
combo_counts.to_csv(output_dir / 'platform_combinations.csv', encoding='utf-8-sig')
print("\nSaved: platform_combinations.csv")

print("\nTop Platform Combinations:")
for combo, row in combo_counts.head(10).iterrows():
    print(f"  {combo}: {row['N_Games']:.0f} games ({row['Pct_Serious']:.0f}% Serious)")

# ============================================================
# Visualizations
# ============================================================
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

# Figure: Platform/Engine/Style associations
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Platform
ax = axes[0]
platform_summary = chi_df[chi_df['Category'] == 'Platform'].sort_values('Pct_Serious', ascending=True)
if len(platform_summary) > 0:
    colors = ['#E74C3C' if p < 0.05 else '#95A5A6' for p in platform_summary['p_value']]
    ax.barh(platform_summary['Value'], platform_summary['Pct_Serious'], color=colors, alpha=0.8, edgecolor='black')
    ax.axvline(overall_pct_serious, color='black', linestyle='--', label=f'Overall ({overall_pct_serious:.1f}%)')
    ax.set_xlabel('% Serious Games')
    ax.set_title('Platform vs Serious\n(Red = significant)', fontsize=11, fontweight='bold')
    ax.legend()

# Engine
ax = axes[1]
engine_summary = chi_df[chi_df['Category'] == 'Engine'].sort_values('Pct_Serious', ascending=True)
if len(engine_summary) > 0:
    colors = ['#E74C3C' if p < 0.05 else '#95A5A6' for p in engine_summary['p_value']]
    ax.barh(engine_summary['Value'], engine_summary['Pct_Serious'], color=colors, alpha=0.8, edgecolor='black')
    ax.axvline(overall_pct_serious, color='black', linestyle='--', label=f'Overall ({overall_pct_serious:.1f}%)')
    ax.set_xlabel('% Serious Games')
    ax.set_title('Game Engine vs Serious\n(Red = significant)', fontsize=11, fontweight='bold')
    ax.legend()

# Style
ax = axes[2]
style_summary = chi_df[chi_df['Category'] == 'Style'].sort_values('Pct_Serious', ascending=True)
if len(style_summary) > 0:
    colors = ['#E74C3C' if p < 0.05 else '#95A5A6' for p in style_summary['p_value']]
    ax.barh(style_summary['Value'], style_summary['Pct_Serious'], color=colors, alpha=0.8, edgecolor='black')
    ax.axvline(overall_pct_serious, color='black', linestyle='--', label=f'Overall ({overall_pct_serious:.1f}%)')
    ax.set_xlabel('% Serious Games')
    ax.set_title('Graphical Style vs Serious\n(Red = significant)', fontsize=11, fontweight='bold')
    ax.legend()

plt.suptitle('Multi-Value Variable Associations with Serious Games', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '24_multivalue_associations.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 24_multivalue_associations.png")

# Figure: Platform combination heatmap
fig, ax = plt.subplots(figsize=(10, 8))
top_combos = combo_counts.head(15)
colors = ['#E74C3C' if pct > 50 else '#4A90D9' for pct in top_combos['Pct_Serious']]
ax.barh(range(len(top_combos)), top_combos['Pct_Serious'], color=colors, alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(top_combos)))
ax.set_yticklabels(top_combos.index)
ax.axvline(overall_pct_serious, color='black', linestyle='--', label=f'Overall ({overall_pct_serious:.1f}%)')
ax.set_xlabel('% Serious Games')
ax.set_title('Platform Combinations vs Serious\n(Top 15 by frequency)', fontsize=12, fontweight='bold')
ax.legend()

# Add counts
for i, (idx, row) in enumerate(top_combos.iterrows()):
    ax.text(row['Pct_Serious'] + 2, i, f'n={row["N_Games"]:.0f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(output_dir / '25_platform_combinations.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 25_platform_combinations.png")

print("\n" + "=" * 70)
print("MULTI-VALUE ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nSignificant associations found: {chi_df['Significant'].sum()}")
