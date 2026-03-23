import pandas as pd
import numpy as np
from scipy.stats import kruskal
import scikit_posthocs as sp  # Require installation: pip install scikit-posthocs
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import sys

warnings.filterwarnings('ignore')

# ============================================================
# Plotting Style and Font Settings (Internationalized)
# ============================================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ============================================================
# Step 1: Load Data
# ============================================================
# Changed to relative path for reproducibility
file_path = 'sample_data.csv'

print("Reading statistical data...")

encodings = ['utf-8-sig', 'utf-8', 'gbk', 'gb2312', 'gb18030', 'latin1']
df = None

for enc in encodings:
    try:
        df = pd.read_csv(file_path, encoding=enc)
        print(f"✓ Successfully read file using {enc} encoding")
        break
    except UnicodeDecodeError:
        continue
    except Exception as e:
        print(f"Error using {enc} encoding: {e}")
        continue

if df is None:
    print("❌ Failed to read file. Please check file encoding and path.")
    sys.exit()

# ============================================================
# Step 2: Data Cleaning and Column Mapping
# ============================================================
# Ensure these match the English column names in your CSV
cluster_col = 'Cluster_Label'
cai_col = 'Comprehensive_Index'  # Or whatever English name you used for CAI

# Check if columns exist
if cluster_col not in df.columns or cai_col not in df.columns:
    print(f"\n⚠️ Error: Column names do not match!")
    print(f"Columns in CSV: {df.columns.tolist()}")
    print(f"Target columns: '{cluster_col}' and '{cai_col}'")
    sys.exit()

# Extract and rename
df_analysis = df[[cluster_col, cai_col]].copy()
df_analysis.columns = ['Cluster', 'CAI']
df_analysis = df_analysis.dropna()  # Ensure no missing values

print(f"✓ Data cleaning completed. Valid samples: {len(df_analysis)}")
print(f"✓ Cluster categories: {sorted(df_analysis['Cluster'].unique())}")

# ============================================================
# Step 3: Descriptive Statistics
# ============================================================
print("\n" + "=" * 60)
print("1. Descriptive Statistics")
print("=" * 60)

stats = df_analysis.groupby('Cluster')['CAI'].agg([
    ('Count', 'count'),
    ('Mean', 'mean'),
    ('Std', 'std'),
    ('Min', 'min'),
    ('Median', 'median'),
    ('Max', 'max')
])
print(stats.round(4))
stats.to_csv('1_descriptive_stats.csv', encoding='utf-8-sig')

# ============================================================
# Step 4: Kruskal-Wallis H Test
# ============================================================
print("\n" + "=" * 60)
print("2. Kruskal-Wallis H Test")
print("=" * 60)

clusters = sorted(df_analysis['Cluster'].unique())
groups = [df_analysis.loc[df_analysis['Cluster'] == c, 'CAI'].values for c in clusters]

H_stat, p_value_kw = kruskal(*groups)

print(f"H-statistic: {H_stat:.4f}")
print(f"p-value:     {p_value_kw:.6g}")

if p_value_kw < 0.05:
    print("✓ Conclusion: Significant difference (p < 0.05). Proceeding to post-hoc test.")
else:
    print("⚠ Conclusion: No significant difference (p >= 0.05). Post-hoc test not required.")

# Save KW results
with open('2_kruskal_wallis_result.txt', 'w', encoding='utf-8') as f:
    f.write(f"Kruskal-Wallis Test Results\n")
    f.write(f"H-statistic: {H_stat:.4f}\n")
    f.write(f"p-value: {p_value_kw:.6g}\n")
    f.write(f"Significant: {p_value_kw < 0.05}\n")

# ============================================================
# Step 5: Post-hoc Analysis (Dunn's Test with Bonferroni)
# ============================================================
if p_value_kw < 0.05:
    print("\n" + "=" * 60)
    print("3. Post-hoc Analysis: Dunn's Test (Bonferroni Corrected)")
    print("=" * 60)

    # Execute Dunn's Test
    dunn_matrix = sp.posthoc_dunn(df_analysis, val_col='CAI', group_col='Cluster', p_adjust='bonferroni')

    # Ensure matrix index sorting
    dunn_matrix = dunn_matrix.loc[clusters, clusters]

    print("Pairwise Comparison p-value Matrix (Adjusted):")
    print(dunn_matrix.round(6))

    # Extract results as a list
    results_list = []
    n_clusters = len(clusters)
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            c1, c2 = clusters[i], clusters[j]
            p_adj = dunn_matrix.loc[c1, c2]

            # Mark significance
            if p_adj < 0.001:
                sig = '***'
            elif p_adj < 0.01:
                sig = '**'
            elif p_adj < 0.05:
                sig = '*'
            else:
                sig = 'ns'

            results_list.append({
                'Group 1': f'Cluster {c1}',
                'Group 2': f'Cluster {c2}',
                'Test': "Dunn's (Bonferroni)",
                'p_adj': p_adj,
                'Significance': sig
            })
            print(f"Cluster {c1} vs {c2}: p={p_adj:.6f} ({sig})")

    # Save results
    posthoc_df = pd.DataFrame(results_list)
    posthoc_df.to_csv('3_posthoc_dunn_results.csv', index=False, encoding='utf-8-sig')

    # --- Plot p-value Heatmap ---
    plt.figure(figsize=(8, 6))
    mask = np.triu(np.ones_like(dunn_matrix, dtype=bool))  # Mask upper triangle

    sns.heatmap(dunn_matrix, annot=True, fmt='.3f', cmap='RdYlGn_r',
                mask=mask, vmin=0, vmax=0.05, center=0.025,
                linewidths=1, linecolor='white',
                cbar_kws={'label': 'Bonferroni Corrected p-value'})

    plt.title("Dunn's Test Pairwise Comparison (p-values)", fontsize=14)
    plt.tight_layout()
    plt.savefig('4_dunns_test_heatmap.png', dpi=300)
    plt.show()

# ============================================================
# Step 6: Comprehensive Visualization (Boxplot + Violin Plot)
# ============================================================
print("\nGenerating publication-quality visualization charts...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Prepare colors
colors = sns.color_palette("Set3", len(clusters))

# --- Plot 1: Boxplot ---
sns.boxplot(x='Cluster', y='CAI', data=df_analysis, ax=axes[0],
            palette=colors, width=0.5, showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "black", "markersize": 5})

axes[0].set_title(f'Kruskal-Wallis Test\n(H={H_stat:.2f}, p={p_value_kw:.4g})', fontsize=12)
axes[0].set_xlabel('Cluster Label')
axes[0].set_ylabel('Comprehensive Activity Index (CAI)')

# --- Plot 2: Violin Plot ---
sns.violinplot(x='Cluster', y='CAI', data=df_analysis, ax=axes[1],
               palette=colors, inner='quartile')
axes[1].set_title('Distribution Density of CAI', fontsize=12)
axes[1].set_xlabel('Cluster Label')
axes[1].set_ylabel('CAI Density')

plt.tight_layout()
plt.savefig('5_cai_distribution_analysis.png', dpi=300)
plt.show()

print("\n" + "=" * 60)
print("✅ Analysis complete! All files saved to the current directory.")
print("=" * 60)
print("Generated Files Explanation:")
print("1. 1_descriptive_stats.csv     -> Means, standard deviations, etc.")
print("2. 2_kruskal_wallis_result.txt -> Global difference test results")
print("3. 3_posthoc_dunn_results.csv  -> Detailed pairwise comparison list")
print("4. 4_dunns_test_heatmap.png    -> Pairwise comparison heatmap")
print("5. 5_cai_distribution_analysis.png -> Publication figures (Boxplot + Violin plot)")