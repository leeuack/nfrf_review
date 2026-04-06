"""
Generate all 16 figures used in the NFRF Gamification Review paper.
Reads from the V5 coded Excel and outputs to imgs/ folder.

Figures 1-6:   Descriptive & Group Comparison (Initial Analysis)
Figures 7-10:  Multiplayer Design Patterns
Figures 11-16: PCA, Clustering, and Design Space Analysis
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
BASE = Path(__file__).resolve().parent
EXCEL_PATH = BASE / 'Precedent Game Review V5_coded.xlsx'
OUTPUT_DIR = BASE / 'imgs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 200

# ── Colour palette (RColorBrewer "Dark2") ────────────────────
# brewer.pal(7, "Dark2"):
#   "#1B9E77" "#D95F02" "#7570B3" "#E7298A" "#66A61E" "#E6AB02" "#A6761D"
COLORS = {
    'serious':       '#D95F02',   # Dark2 burnt orange
    'commercial':    '#6964A3',   # custom muted purple
    'cluster_0':     '#1B9E77',   # Dark2 dark teal
    'cluster_1':     '#D95F02',   # Dark2 burnt orange
    'cluster_2':     '#7570B3',   # Dark2 muted purple
    'cluster_3':     '#E7298A',   # Dark2 magenta-pink
    'arrow':         '#A6761D',   # Dark2 brown
    'elbow_line':    '#7570B3',   # Dark2 muted purple
    'elbow_marker':  '#1B9E77',   # Dark2 dark teal
    'positive_corr': '#D95F02',   # Dark2 burnt orange
    'negative_corr': '#6964A3',   # custom muted purple (matches commercial)
    'cut_2':         '#D95F02',   # Dark2 burnt orange
    'cut_4':         '#7570B3',   # Dark2 muted purple
    'cut_8':         '#66A61E',   # Dark2 olive green
    'heatmap_cmap':  'PuOr',      # purple-orange diverging (matches palette)
    'pca_bar':       '#7570B3',   # Dark2 muted purple
    'pca_cum':       '#D95F02',   # Dark2 burnt orange
    'outlier_label': '#E6AB02',   # Dark2 golden yellow
}

S = COLORS['serious']
C = COLORS['commercial']

# ── Global plot style ────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titleweight': 'bold',
    'axes.titlesize': 12,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})

# ============================================================
# CODE DICTIONARIES
# ============================================================
complexity_codes = {0: 'N/A', 1: 'Low', 2: 'Medium', 3: 'High'}
moddability_codes = {0: 'Low', 1: 'Medium', 2: 'High'}
scale_codes = {0: 'N/A', 1: 'Bottom-up', 2: 'Top-down', 3: 'Ambiguous'}
platform_codes = {0: 'PC', 1: 'Xbox', 2: 'PS', 3: 'Switch', 4: 'Mobile', 5: 'Web', 6: 'Physical'}
multiplayer_type_codes = {0: 'Singleplayer', 1: 'Co-op', 2: 'Competitive', 3: 'Mixed'}
multiplayer_func_codes = {
    0: 'N/A (Single)',
    1: 'P2P+Server\n(Online+Local)',
    2: 'P2P Online',
    3: 'P2P\n(Online+Local)',
    4: 'Physical',
    5: 'Server Online',
    6: 'Split-screen',
}

# ============================================================
# LOAD DATA
# ============================================================
print("Loading V5 data...")
df = pd.read_excel(EXCEL_PATH, 'Coded V5', header=0)
print(f"  {len(df)} games: {df['Serious?'].sum()} serious, "
      f"{len(df) - df['Serious?'].sum()} non-serious")

serious_df = df[df['Serious?'] == 1]
nonserious_df = df[df['Serious?'] == 0]

def save_fig(fig, filename):
    fig.savefig(OUTPUT_DIR / f'{filename}.png', dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  -> {filename}.png")


# ╔════════════════════════════════════════════════════════════╗
# ║  FIGURES 1-6: DESCRIPTIVE & GROUP COMPARISON              ║
# ╚════════════════════════════════════════════════════════════╝

# ── Figure 1: Summary Statistics ─────────────────────────────
print("\n[01/16] Summary Statistics")
measurable_vars = ['Mechanical Complexity', 'Educational Complexity',
                   'Narrative Complexity', 'Moddability', 'Overall_Accessibility']

fig, axes = plt.subplots(1, len(measurable_vars), figsize=(15, 4))
for i, var in enumerate(measurable_vars):
    ax = axes[i]
    s_data = serious_df[var]
    ns_data = nonserious_df[var]
    means = [ns_data.mean(), s_data.mean()]
    stds = [ns_data.std(), s_data.std()]
    bars = ax.bar([0, 1], means, yerr=stds, color=[C, S], alpha=0.85, capsize=5,
                  edgecolor='white', linewidth=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f'Non-Serious\n(n={len(nonserious_df)})',
                        f'Serious\n(n={len(serious_df)})'])
    ax.set_title(var.replace('_', ' '), fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean Score')
    for j, (bar, mean) in enumerate(zip(bars, means)):
        ax.annotate(f'{mean:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, mean),
                    xytext=(0, 5), textcoords='offset points',
                    ha='center', fontsize=10)
fig.suptitle('Summary Statistics: Measurable Variables by Game Type',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
save_fig(fig, '01_summary_statistics')

# ── Figure 2: Complexity Comparison (violin plots) ───────────
print("[02/16] Complexity Comparison")
complexity_vars = ['Mechanical Complexity', 'Educational Complexity',
                   'Narrative Complexity']
fig, axes = plt.subplots(1, 3, figsize=(12, 5))
np.random.seed(42)
for i, var in enumerate(complexity_vars):
    ax = axes[i]
    data_to_plot = [nonserious_df[var].dropna(), serious_df[var].dropna()]
    parts = ax.violinplot(data_to_plot, positions=[0, 1],
                          showmeans=True, showmedians=True)
    for j, pc in enumerate(parts['bodies']):
        pc.set_facecolor([C, S][j])
        pc.set_alpha(0.7)
    for key in ('cmeans', 'cmedians', 'cbars', 'cmins', 'cmaxes'):
        if key in parts:
            parts[key].set_color('#333333')
    for j, (pos, data) in enumerate(zip([0, 1], data_to_plot)):
        jitter = np.random.uniform(-0.1, 0.1, len(data))
        ax.scatter([pos + jitter[k] for k in range(len(data))], data,
                   alpha=0.5, s=30, color=[C, S][j], edgecolor='white',
                   linewidths=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Non-Serious', 'Serious'])
    ax.set_ylabel('Score (0=N/A, 1=Low, 2=Medium, 3=High)')
    ax.set_title(var, fontsize=12, fontweight='bold')
    ax.set_ylim(-0.5, 3.5)
fig.suptitle('Complexity Dimensions: Serious vs Non-Serious Games',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig(fig, '02_complexity_comparison')

# ── Figure 3: Accessibility Analysis ─────────────────────────
print("[03/16] Accessibility Analysis")
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for idx_a, (access_var, title) in enumerate([
    ('Platform_Accessibility',
     'Platform Accessibility\n(Web/Physical=3, PC/Mobile=2-2.5, Console=1)'),
    ('Graphical_Accessibility',
     'Graphical Accessibility\n(Interface=3, Cartoon=2.5, Abstract=2, Pixel/Realistic=1-1.5)'),
]):
    ax = axes[idx_a]
    s_data = serious_df[access_var]
    ns_data = nonserious_df[access_var]
    ax.hist([ns_data, s_data], bins=np.arange(0.5, 4, 0.5),
            label=['Non-Serious', 'Serious'], color=[C, S], alpha=0.75,
            edgecolor='white', linewidth=0.6)
    ax.set_xlabel(f'{access_var.replace("_", " ")} Score')
    ax.set_ylabel('Count')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.legend()

ax = axes[2]
s_mean = serious_df['Overall_Accessibility'].mean()
ns_mean = nonserious_df['Overall_Accessibility'].mean()
bars = ax.bar(['Non-Serious', 'Serious'], [ns_mean, s_mean],
              color=[C, S], alpha=0.85, edgecolor='white', linewidth=0.8)
ax.set_ylabel('Mean Overall Accessibility')
ax.set_title('Overall Accessibility Comparison', fontsize=11, fontweight='bold')
ax.set_ylim(0, 3)
for bar, val in zip(bars, [ns_mean, s_mean]):
    ax.annotate(f'{val:.2f}',
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 5), textcoords='offset points',
                ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
save_fig(fig, '03_accessibility_analysis')

# ── Figure 4: Correlation Heatmap ────────────────────────────
print("[04/16] Correlation Heatmap")
corr_vars = ['Serious?', 'Mechanical Complexity', 'Educational Complexity',
             'Narrative Complexity', 'Moddability', 'Overall_Accessibility']
corr_matrix = df[corr_vars].corr()
fig, ax = plt.subplots(figsize=(8, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap=COLORS['heatmap_cmap'], center=0, vmin=-1, vmax=1,
            ax=ax, square=True,
            cbar_kws={'label': 'Correlation Coefficient'},
            linewidths=0.5, linecolor='white')
ax.set_title('Correlation Matrix: Key Variables\n(Focus on Measurable Outcomes)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
save_fig(fig, '04_correlation_heatmap')

# ── Figure 5: Platform Combinations ──────────────────────────
print("[05/16] Platform Combinations")

def get_platform_combo(platform_str):
    if pd.isna(platform_str):
        return 'Unknown'
    codes = sorted([int(x.strip()) for x in str(platform_str).split(',')])
    labels = [platform_codes.get(c, str(c)) for c in codes]
    return ' + '.join(labels)

df['Platform_Combo'] = df['Platform'].apply(get_platform_combo)
combo_stats = df.groupby('Platform_Combo').agg(
    {'Serious?': ['sum', 'count']}).reset_index()
combo_stats.columns = ['Platform_Combo', 'Serious_Count', 'Total']
combo_stats['Pct_Serious'] = combo_stats['Serious_Count'] / combo_stats['Total'] * 100
combo_stats = combo_stats[combo_stats['Total'] >= 2].sort_values('Total', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
colors_plat = [S if pct > 50 else C for pct in combo_stats['Pct_Serious']]
bars = ax.barh(range(len(combo_stats)), combo_stats['Pct_Serious'],
               color=colors_plat, alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_yticks(range(len(combo_stats)))
ax.set_yticklabels([f"{row['Platform_Combo']} (n={row['Total']})"
                    for _, row in combo_stats.iterrows()], fontsize=9)
ax.set_xlabel('% Serious Games')
ax.set_title('Platform Combinations: % Serious Games\n'
             '(Orange = Majority Serious, Purple = Majority Non-Serious)',
             fontsize=12, fontweight='bold')
ax.axvline(x=50, color='gray', linestyle='--', alpha=0.7, label='50% threshold')
ax.set_xlim(0, 105)
for i, (bar, pct) in enumerate(zip(bars, combo_stats['Pct_Serious'])):
    ax.annotate(f'{pct:.0f}%', xy=(pct + 2, i), va='center', fontsize=9)
plt.tight_layout()
save_fig(fig, '05_platform_combinations')

# ── Figure 6: Ordinal Distributions ──────────────────────────
print("[06/16] Ordinal Distributions")
ordinal_vars = [
    ('Mechanical Complexity', complexity_codes),
    ('Educational Complexity', complexity_codes),
    ('Moddability', moddability_codes),
    ('Scale', scale_codes),
]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()
for i, (var, codes) in enumerate(ordinal_vars):
    ax = axes[i]
    s_counts = serious_df[var].value_counts().sort_index()
    ns_counts = nonserious_df[var].value_counts().sort_index()
    all_codes = sorted(set(s_counts.index) | set(ns_counts.index))
    x = np.arange(len(all_codes))
    width = 0.35
    vals_s = [s_counts.get(c, 0) for c in all_codes]
    vals_ns = [ns_counts.get(c, 0) for c in all_codes]
    labels = [f"{codes.get(int(c), c)}\n({int(c)})" for c in all_codes]
    ax.bar(x - width / 2, vals_ns, width, label='Non-Serious', color=C,
           alpha=0.85, edgecolor='white', linewidth=0.6)
    ax.bar(x + width / 2, vals_s, width, label='Serious', color=S,
           alpha=0.85, edgecolor='white', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Count')
    ax.set_title(var, fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
fig.suptitle('Ordinal Variable Distributions: Code Labels Shown',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig(fig, '06_ordinal_distributions')


# ╔════════════════════════════════════════════════════════════╗
# ║  FIGURES 7-10: MULTIPLAYER DESIGN PATTERNS                ║
# ╚════════════════════════════════════════════════════════════╝

# ── Figure 7: Multiplayer Type Preference ────────────────────
print("[07/16] Multiplayer Type Preference")
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

types = sorted(df['Multiplayer Type'].dropna().unique())
type_labels = [multiplayer_type_codes.get(int(t), str(t)) for t in types]
s_counts_mp = [len(serious_df[serious_df['Multiplayer Type'] == t]) for t in types]
ns_counts_mp = [len(nonserious_df[nonserious_df['Multiplayer Type'] == t]) for t in types]

ax = axes[0]
x = np.arange(len(types))
width = 0.35
ax.bar(x - width / 2, ns_counts_mp, width, label='Non-Serious', color=C,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.bar(x + width / 2, s_counts_mp, width, label='Serious', color=S,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(type_labels)
ax.set_ylabel('Count')
ax.set_title('Multiplayer Type Distribution', fontweight='bold')
ax.legend()
for i_b, (ns, s_v) in enumerate(zip(ns_counts_mp, s_counts_mp)):
    ax.annotate(str(ns), xy=(i_b - width / 2, ns + 0.5), ha='center', fontsize=9)
    ax.annotate(str(s_v), xy=(i_b + width / 2, s_v + 0.5), ha='center', fontsize=9)

ax = axes[1]
s_pct = [c / len(serious_df) * 100 for c in s_counts_mp]
ns_pct = [c / len(nonserious_df) * 100 for c in ns_counts_mp]
ax.bar(x - width / 2, ns_pct, width, label='Non-Serious', color=C,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.bar(x + width / 2, s_pct, width, label='Serious', color=S,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(type_labels)
ax.set_ylabel('% Within Game Type')
ax.set_title('Multiplayer Type (% of Each Category)', fontweight='bold')
ax.legend()

ax = axes[2]
s_single = len(serious_df[serious_df['Multiplayer Type'] == 0])
s_multi = len(serious_df[serious_df['Multiplayer Type'] > 0])
ns_single = len(nonserious_df[nonserious_df['Multiplayer Type'] == 0])
ns_multi = len(nonserious_df[nonserious_df['Multiplayer Type'] > 0])
categories = ['Singleplayer\nOnly', 'Has\nMultiplayer']
s_vals = [s_single / len(serious_df) * 100, s_multi / len(serious_df) * 100]
ns_vals = [ns_single / len(nonserious_df) * 100, ns_multi / len(nonserious_df) * 100]
x2 = np.arange(2)
ax.bar(x2 - width / 2, ns_vals, width, label='Non-Serious', color=C,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.bar(x2 + width / 2, s_vals, width, label='Serious', color=S,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_xticks(x2)
ax.set_xticklabels(categories)
ax.set_ylabel('% of Games')
ax.set_title('Singleplayer vs Multiplayer', fontweight='bold')
ax.legend()
for i_b, (ns_v, s_v) in enumerate(zip(ns_vals, s_vals)):
    ax.annotate(f'{ns_v:.0f}%', xy=(i_b - width / 2, ns_v + 2),
                ha='center', fontsize=10, fontweight='bold')
    ax.annotate(f'{s_v:.0f}%', xy=(i_b + width / 2, s_v + 2),
                ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
save_fig(fig, '07_multiplayer_type_preference')

# ── Figure 8: Multiplayer Functionality ──────────────────────
print("[08/16] Multiplayer Functionality")
s_multi_df = serious_df[serious_df['Multiplayer Type'] > 0]
ns_multi_df = nonserious_df[nonserious_df['Multiplayer Type'] > 0]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
funcs = sorted(df['Multiplayer functionality'].dropna().unique())
funcs_filtered = [f for f in funcs if f > 0]
func_labels = [multiplayer_func_codes.get(int(f), str(f)) for f in funcs_filtered]
s_func = ([len(s_multi_df[s_multi_df['Multiplayer functionality'] == f])
           for f in funcs_filtered] if len(s_multi_df) > 0
          else [0] * len(funcs_filtered))
ns_func = [len(ns_multi_df[ns_multi_df['Multiplayer functionality'] == f])
           for f in funcs_filtered]
x = np.arange(len(funcs_filtered))
width = 0.35
ax.bar(x - width / 2, ns_func, width,
       label=f'Non-Serious (n={len(ns_multi_df)})', color=C,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.bar(x + width / 2, s_func, width,
       label=f'Serious (n={len(s_multi_df)})', color=S,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(func_labels, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Count')
ax.set_title('Multiplayer Functionality\n(Only Games WITH Multiplayer)',
             fontweight='bold')
ax.legend()

ax = axes[1]
s_physical = len(s_multi_df[s_multi_df['Multiplayer functionality'] == 4])
s_digital = len(s_multi_df[s_multi_df['Multiplayer functionality'] != 4])
ns_physical = len(ns_multi_df[ns_multi_df['Multiplayer functionality'] == 4])
ns_digital = len(ns_multi_df[ns_multi_df['Multiplayer functionality'] != 4])
categories = ['Physical\n(Board Games)', 'Digital\n(Online/Local)']
s_pcts = ([s_physical / len(s_multi_df) * 100, s_digital / len(s_multi_df) * 100]
          if len(s_multi_df) > 0 else [0, 0])
ns_pcts = [ns_physical / len(ns_multi_df) * 100, ns_digital / len(ns_multi_df) * 100]
x2 = np.arange(2)
ax.bar(x2 - width / 2, ns_pcts, width, label='Non-Serious', color=C,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.bar(x2 + width / 2, s_pcts, width, label='Serious', color=S,
       alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_xticks(x2)
ax.set_xticklabels(categories)
ax.set_ylabel('% of Multiplayer Games')
ax.set_title('Physical vs Digital Multiplayer', fontweight='bold')
ax.legend()
for i_b, (ns_v, s_v) in enumerate(zip(ns_pcts, s_pcts)):
    ax.annotate(f'{ns_v:.0f}%', xy=(i_b - width / 2, ns_v + 2),
                ha='center', fontsize=10, fontweight='bold')
    ax.annotate(f'{s_v:.0f}%', xy=(i_b + width / 2, s_v + 2),
                ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
save_fig(fig, '08_multiplayer_functionality')

# ── Figure 9: Multiplayer & Complexity ───────────────────────
print("[09/16] Multiplayer Complexity")
df['Has_Multiplayer'] = (df['Multiplayer Type'] > 0).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax_i, (ax, comp_var) in enumerate(zip(axes,
        ['Educational Complexity', 'Mechanical Complexity'])):
    groups = df.groupby(['Has_Multiplayer', 'Serious?'])[comp_var].mean().unstack()
    x = np.arange(2)
    width = 0.35
    labels = ['Singleplayer', 'Has Multiplayer']
    if 0 in groups.columns and 1 in groups.columns:
        ax.bar(x - width / 2, groups[0], width, label='Non-Serious', color=C,
               alpha=0.85, edgecolor='white', linewidth=0.6)
        ax.bar(x + width / 2, groups[1], width, label='Serious', color=S,
               alpha=0.85, edgecolor='white', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f'Mean {comp_var}')
    ax.set_title(f'{comp_var}\nby Multiplayer Status', fontweight='bold')
    ax.legend()
    ax.set_ylim(0, 3.5)
plt.tight_layout()
save_fig(fig, '09_multiplayer_complexity')

# ── Figure 10: Multiplayer Correlations ──────────────────────
print("[10/16] Multiplayer Correlations")
corr_mp = {}
corr_mp['Multiplayer Type\n(0=Single, 3=Mixed)'] = \
    df['Multiplayer Type'].corr(df['Serious?'])
corr_mp['Multiplayer Functionality\n(0=N/A to 6=Split-screen)'] = \
    df['Multiplayer functionality'].corr(df['Serious?'])
corr_mp['Has Multiplayer\n(Binary)'] = \
    df['Has_Multiplayer'].corr(df['Serious?'])
df_mp = df[df['Has_Multiplayer'] == 1].copy()
df_mp['Is_Physical'] = (df_mp['Multiplayer functionality'] == 4).astype(int)
corr_mp['Physical Multiplayer\n(Among MP games)'] = (
    df_mp['Is_Physical'].corr(df_mp['Serious?']) if len(df_mp) > 0 else 0)

fig, ax = plt.subplots(figsize=(10, 5))
labels_corr = list(corr_mp.keys())
vals_corr = list(corr_mp.values())
colors_corr = [COLORS['positive_corr'] if v > 0 else COLORS['negative_corr']
               for v in vals_corr]
bars = ax.barh(range(len(labels_corr)), vals_corr, color=colors_corr,
               alpha=0.85, edgecolor='white', linewidth=0.6)
ax.set_yticks(range(len(labels_corr)))
ax.set_yticklabels(labels_corr)
ax.set_xlabel('Correlation with Serious?')
ax.set_title('Multiplayer Variables: Correlation with Being a Serious Game\n'
             '(Orange = Positive, Purple = Negative)', fontweight='bold')
ax.axvline(x=0, color='gray', linestyle='-', alpha=0.5)
for i_b, (bar, corr_v) in enumerate(zip(bars, vals_corr)):
    offset = 0.02 if corr_v >= 0 else -0.1
    ax.annotate(f'{corr_v:.2f}', xy=(corr_v + offset, i_b),
                va='center', fontsize=11, fontweight='bold')
ax.set_xlim(-0.6, 0.7)
plt.tight_layout()
save_fig(fig, '10_multiplayer_correlations')


# ╔════════════════════════════════════════════════════════════╗
# ║  FIGURES 11-16: PCA, CLUSTERING & DESIGN SPACE            ║
# ╚════════════════════════════════════════════════════════════╝

features = ['Mechanical Complexity', 'Educational Complexity',
            'Narrative Complexity', 'Moddability', 'Multiplayer Type',
            'Multiplayer functionality', 'Scale', 'Overall_Accessibility']

X = df[features].fillna(0).values
y = df['Serious?'].values
game_names = df['Game Name'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=4)
scores = pca.fit_transform(X_scaled)
var_explained = pca.explained_variance_ratio_ * 100
cumulative = np.cumsum(var_explained)
loadings = pca.components_.T

# ── Figure 11: PCA Explanation ───────────────────────────────
print("[11/16] PCA Explanation")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
x_pc = np.arange(1, len(var_explained) + 1)
ax.bar(x_pc, var_explained, alpha=0.85, color=COLORS['pca_bar'],
       edgecolor='white', linewidth=0.6, label='Individual')
ax.plot(x_pc, cumulative, 'o-', color=COLORS['pca_cum'], linewidth=2,
        markersize=8, label='Cumulative')
ax.axhline(y=70, color='gray', linestyle='--', alpha=0.5, label='70% threshold')
ax.set_xlabel('Principal Component')
ax.set_ylabel('Variance Explained (%)')
ax.set_title('PCA: How Much Information Each Component Captures', fontweight='bold')
ax.set_xticks(x_pc)
ax.set_xticklabels([f'PC{i}' for i in x_pc])
ax.legend()
for i_pc, (v, c_v) in enumerate(zip(var_explained, cumulative)):
    ax.annotate(f'{v:.1f}%', xy=(i_pc + 1, v + 2), ha='center', fontsize=9)

ax = axes[1]
loading_df = pd.DataFrame(loadings[:, :2], index=features, columns=['PC1', 'PC2'])
sns.heatmap(loading_df, annot=True, fmt='.2f', cmap=COLORS['heatmap_cmap'],
            center=0, ax=ax, cbar_kws={'label': 'Loading Strength'},
            linewidths=0.5, linecolor='white')
ax.set_title('PCA Loadings: What Each Component Represents', fontweight='bold')
plt.tight_layout()
save_fig(fig, '11_pca_explanation')

print(f"  PC1: {var_explained[0]:.1f}%, PC2: {var_explained[1]:.1f}%, "
      f"Cumulative: {cumulative[1]:.1f}%")

# ── Figure 12: PCA Score Plot ────────────────────────────────
print("[12/16] PCA Score Plot")
fig, ax = plt.subplots(figsize=(12, 9))
for i_g in range(len(scores)):
    color = S if y[i_g] == 1 else C
    ax.scatter(scores[i_g, 0], scores[i_g, 1], c=color, s=100, alpha=0.7,
               edgecolors='white', linewidths=1)

notable = ['EN-Roads', 'C-ROADS / World Climate Simulation',
           'The Climate Trail', 'Minecraft (Java Edition)',
           'ARK: Survival Evolved', 'Terraria']
for i_g, name in enumerate(game_names):
    if name in notable:
        ax.annotate(name, xy=(scores[i_g, 0], scores[i_g, 1]), fontsize=8,
                    xytext=(5, 5), textcoords='offset points')

s_centroid = scores[y == 1].mean(axis=0)
ns_centroid = scores[y == 0].mean(axis=0)
ax.scatter(s_centroid[0], s_centroid[1], c=S, s=300, marker='X',
           edgecolors='black', linewidths=2, zorder=5)
ax.scatter(ns_centroid[0], ns_centroid[1], c=C, s=300, marker='X',
           edgecolors='black', linewidths=2, zorder=5)
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
ax.set_xlabel(f'PC1 ({var_explained[0]:.1f}% variance): '
              'Entertainment ← → Serious', fontsize=12)
ax.set_ylabel(f'PC2 ({var_explained[1]:.1f}% variance): '
              'Low ← → High Complexity', fontsize=12)
ax.set_title('PCA Score Plot: Games in Reduced Design Space\n'
             '(Each point = one game)', fontsize=14, fontweight='bold')
legend_elements = [
    Patch(facecolor=S, alpha=0.7, label=f'Serious (n={sum(y == 1)})'),
    Patch(facecolor=C, alpha=0.7, label=f'Non-Serious (n={sum(y == 0)})'),
]
ax.legend(handles=legend_elements, loc='upper right')
plt.tight_layout()
save_fig(fig, '12_pca_score_plot')

# ── Figure 13: PCA Biplot ────────────────────────────────────
print("[13/16] PCA Biplot")
fig, ax = plt.subplots(figsize=(12, 9))
for i_g in range(len(scores)):
    color = S if y[i_g] == 1 else C
    ax.scatter(scores[i_g, 0], scores[i_g, 1], c=color, s=80, alpha=0.5,
               edgecolors='white', linewidths=0.5)
scale_arrow = 3.5
for i_f, feat in enumerate(features):
    ax.annotate('', xy=(loadings[i_f, 0] * scale_arrow,
                        loadings[i_f, 1] * scale_arrow),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color=COLORS['arrow'], lw=2))
    ax.annotate(feat.replace(' ', '\n'),
                xy=(loadings[i_f, 0] * scale_arrow * 1.15,
                    loadings[i_f, 1] * scale_arrow * 1.15),
                fontsize=9, ha='center', va='center',
                color=COLORS['arrow'], fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
ax.set_xlabel(f'PC1 ({var_explained[0]:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({var_explained[1]:.1f}%)', fontsize=12)
ax.set_title('PCA Biplot: Games + Variable Directions\n'
             '(Arrows show which variables pull games in each direction)',
             fontsize=14, fontweight='bold')
legend_elements = [
    Patch(facecolor=S, alpha=0.5, label='Serious'),
    Patch(facecolor=C, alpha=0.5, label='Non-Serious'),
]
ax.legend(handles=legend_elements, loc='upper right')
plt.tight_layout()
save_fig(fig, '13_pca_biplot')

# ── Figure 14: K-Means Elbow ────────────────────────────────
print("[14/16] K-Means Elbow")
fig, ax = plt.subplots(figsize=(10, 6))
wcss = []
K_range = range(2, 10)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
ax.plot(K_range, wcss, 'o-', color=COLORS['elbow_line'], linewidth=2,
        markersize=10, markerfacecolor=COLORS['elbow_marker'],
        markeredgecolor='white', markeredgewidth=1.5)
ax.axvline(x=4, color=S, linestyle='--', linewidth=2, label='Selected: K=4')
ax.set_xlabel('Number of Clusters (K)', fontsize=12)
ax.set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12)
ax.set_title('K-Means: Finding Optimal Number of Clusters\n(Elbow Method)',
             fontsize=14, fontweight='bold')
ax.set_xticks(list(K_range))
ax.legend()
ax.annotate('Elbow point\n(diminishing returns)', xy=(4, wcss[2]),
            xytext=(5.5, wcss[2] + 30), fontsize=10,
            arrowprops=dict(arrowstyle='->', color='gray'))
plt.tight_layout()
save_fig(fig, '14_kmeans_elbow')

# ── K-Means fit (shared for Figures 15 & 16) ─────────────────
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
df['Cluster'] = clusters

cluster_colors = [COLORS['cluster_0'], COLORS['cluster_1'],
                  COLORS['cluster_2'], COLORS['cluster_3']]

# ── Figure 15: K-Means Clusters on PCA ───────────────────────
print("[15/16] K-Means Clusters PCA")

pca2 = PCA(n_components=2)
scores2 = pca2.fit_transform(X_scaled)
var_exp2 = pca2.explained_variance_ratio_ * 100

fig, ax = plt.subplots(figsize=(16, 12))
for i_g in range(len(scores2)):
    c_idx = clusters[i_g]
    is_serious = y[i_g]
    cluster_serious_pct = df[df['Cluster'] == c_idx]['Serious?'].mean()
    is_outlier = ((is_serious == 1 and cluster_serious_pct < 0.3) or
                  (is_serious == 0 and cluster_serious_pct > 0.7))
    marker = 'o' if is_serious == 1 else 's'
    if is_outlier:
        ax.scatter(scores2[i_g, 0], scores2[i_g, 1],
                   c=cluster_colors[c_idx], s=250, marker=marker,
                   edgecolors='black', linewidths=3, alpha=0.9, zorder=5)
        ax.annotate(game_names[i_g], xy=(scores2[i_g, 0], scores2[i_g, 1]),
                    fontsize=9, xytext=(8, 8), textcoords='offset points',
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor=COLORS['outlier_label'],
                              alpha=0.8))
    else:
        ax.scatter(scores2[i_g, 0], scores2[i_g, 1],
                   c=cluster_colors[c_idx], s=100, marker=marker,
                   alpha=0.6, edgecolors='white', linewidths=0.5)

centers_pca2 = pca2.transform(kmeans.cluster_centers_)
for c_idx in range(4):
    cd = df[df['Cluster'] == c_idx]
    sp = cd['Serious?'].mean() * 100
    ax.scatter(centers_pca2[c_idx, 0], centers_pca2[c_idx, 1],
               c=cluster_colors[c_idx], s=500, marker='X',
               edgecolors='black', linewidths=3, zorder=10)
    ax.annotate(f'C{c_idx}\n({sp:.0f}% serious)',
                xy=(centers_pca2[c_idx, 0], centers_pca2[c_idx, 1] - 0.4),
                ha='center', fontsize=11, fontweight='bold')

ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
ax.set_xlabel(f'PC1 ({var_exp2[0]:.1f}%): Entertainment ← → Serious',
              fontsize=12)
ax.set_ylabel(f'PC2 ({var_exp2[1]:.1f}%): Low ← → High Complexity',
              fontsize=12)
ax.set_title('K-Means Clusters with Outlier Games Highlighted\n'
             '(Gold labels = games in "unexpected" clusters; '
             '\u25CB=Serious, \u25A1=Non-Serious)',
             fontsize=14, fontweight='bold')
legend_elements = [
    Patch(facecolor=cluster_colors[0], label=f'Cluster 0 (n={sum(clusters == 0)})'),
    Patch(facecolor=cluster_colors[1], label=f'Cluster 1 (n={sum(clusters == 1)})'),
    Patch(facecolor=cluster_colors[2], label=f'Cluster 2 (n={sum(clusters == 2)})'),
    Patch(facecolor=cluster_colors[3], label=f'Cluster 3 (n={sum(clusters == 3)})'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
           markersize=10, label='Serious Game'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='gray',
           markersize=10, label='Non-Serious Game'),
]
ax.legend(handles=legend_elements, loc='upper right')
plt.tight_layout()
save_fig(fig, '15_kmeans_clusters_pca')

# ── Figure 16: Dendrogram Annotated ──────────────────────────
print("[16/16] Dendrogram Annotated")
Z = linkage(X_scaled, method='ward')
fig, ax = plt.subplots(figsize=(16, 9))
dendrogram(Z, ax=ax, leaf_rotation=90, leaf_font_size=7,
           labels=game_names, color_threshold=12)
cuts = [
    (20, '2 clusters: Serious vs Non-Serious split', COLORS['cut_2']),
    (12, '4 clusters: Major design archetypes', COLORS['cut_4']),
    (7, '~8 clusters: Fine-grained groupings', COLORS['cut_8']),
]
for height, label, color in cuts:
    ax.axhline(y=height, color=color, linestyle='--', linewidth=2, alpha=0.8)
    ax.annotate(label, xy=(0.02, height + 0.5),
                xycoords=('axes fraction', 'data'),
                fontsize=10, color=color, fontweight='bold')
ax.set_xlabel('Games', fontsize=12)
ax.set_ylabel('Distance (Ward)', fontsize=12)
ax.set_title('Hierarchical Clustering: Interpretation at Different Cut Levels\n'
             '(Horizontal lines show where to cut for N clusters)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
save_fig(fig, '16_dendrogram_annotated')


# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("ALL 16 PAPER FIGURES GENERATED SUCCESSFULLY")
print(f"Output folder: {OUTPUT_DIR}")
print("=" * 60)
