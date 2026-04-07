"""
论文级图表生成 — 配合重构后的实验
运行: cd onta2a && python experiments/analyze_results.py
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif',
})

os.makedirs("results/figures", exist_ok=True)

# ============================================================
# 加载数据
# ============================================================
df1 = pd.read_csv("results/tables/exp1_discovery.csv")
df2 = pd.read_csv("results/tables/exp2_pipeline.csv")
df3 = pd.read_csv("results/tables/exp3_incompatibility.csv")
with open("results/tables/exp4_composition.json") as f:
    comp_data = json.load(f)
df5 = pd.read_csv("results/tables/exp5_formalization.csv")
with open("results/tables/exp6_shacl.json") as f:
    shacl_data = json.load(f)
with open("results/tables/exp7_confidence.json") as f:
    conf_data = json.load(f)
with open("results/tables/exp8_real_vs_synthetic.json") as f:
    real_synth = json.load(f)

print("All data loaded.\n")


# ============================================================
# Fig 1: Discovery Methods (Exp 1)
# ============================================================
print("Fig 1: Discovery...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for idx, cat in enumerate(['exact', 'subsumption']):
    ax = axes[idx]
    sub = df1[df1['Category'] == cat]
    methods = sub['Method'].tolist()
    x = np.arange(len(methods))
    w = 0.18
    ax.bar(x - w*1.5, sub['P@1'], w, label='P@1', color='#1976D2')
    ax.bar(x - w*0.5, sub['P@3'], w, label='P@3', color='#388E3C')
    ax.bar(x + w*0.5, sub['R@5'], w, label='R@5', color='#F57C00')
    ax.bar(x + w*1.5, sub['MRR'], w, label='MRR', color='#D32F2F')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha='right', fontsize=8)
    ax.set_ylabel('Score')
    ax.set_title(f'Discovery: {cat.capitalize()} Match')
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/fig1_discovery.pdf")
plt.savefig("results/figures/fig1_discovery.png")
plt.close()


# ============================================================
# Fig 2: End-to-End Pipeline (Exp 2) — 核心图
# ============================================================
print("Fig 2: Pipeline comparison (CORE)...")
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
colors_pipe = ['#90CAF9', '#FFB74D', '#CE93D8', '#66BB6A']

for idx, cat in enumerate(['exact', 'subsumption']):
    ax = axes[idx]
    sub = df2[df2['Category'] == cat]
    pipes = sub['Pipeline'].tolist()
    x = np.arange(len(pipes))
    w = 0.18
    ax.bar(x - w*1.5, sub['P@1'], w, label='P@1', color='#1976D2')
    ax.bar(x - w*0.5, sub['P@3'], w, label='P@3', color='#388E3C')
    ax.bar(x + w*0.5, sub['R@5'], w, label='R@5', color='#F57C00')
    ax.bar(x + w*1.5, sub['MRR'], w, label='MRR', color='#D32F2F')
    ax.set_xticks(x)
    ax.set_xticklabels(pipes, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('Score')
    ax.set_title(f'End-to-End Pipeline: {cat.capitalize()} Match')
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/fig2_pipeline.pdf")
plt.savefig("results/figures/fig2_pipeline.png")
plt.close()


# ============================================================
# Fig 3: Incompatibility Detection (Exp 3) — 核心图
# ============================================================
print("Fig 3: Incompatibility detection (CORE)...")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

methods3 = df3['Method'].tolist()
x = np.arange(len(methods3))
w = 0.22

ax = axes[0]
b1 = ax.bar(x - w, df3['Precision'], w, label='Precision', color='#1976D2')
b2 = ax.bar(x, df3['Recall'], w, label='Recall', color='#388E3C')
b3 = ax.bar(x + w, df3['F1'], w, label='F1', color='#D32F2F')
ax.set_xticks(x)
ax.set_xticklabels(methods3, fontsize=9)
ax.set_ylabel('Score')
ax.set_title('(a) Incompatibility Detection')
ax.set_ylim(0, 1.15)
ax.legend()
ax.grid(axis='y', alpha=0.3)
for bars in [b1, b2, b3]:
    ax.bar_label(bars, fmt='%.2f', fontsize=7, padding=2)

ax2 = axes[1]
fnr_vals = df3['FNR'].tolist()
fpr_vals = df3['FPR'].tolist()
x2 = np.arange(len(methods3))
b4 = ax2.bar(x2 - 0.15, fnr_vals, 0.3, label='FNR (miss rate)', color='#F44336')
b5 = ax2.bar(x2 + 0.15, fpr_vals, 0.3, label='FPR (false alarm)', color='#FF9800')
ax2.set_xticks(x2)
ax2.set_xticklabels(methods3, fontsize=9)
ax2.set_ylabel('Rate (lower is better)')
ax2.set_title('(b) Error Rates')
ax2.set_ylim(0, 1.0)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)
ax2.bar_label(b4, fmt='%.2f', fontsize=8, padding=2)
ax2.bar_label(b5, fmt='%.2f', fontsize=8, padding=2)

plt.tight_layout()
plt.savefig("results/figures/fig3_incompatibility.pdf")
plt.savefig("results/figures/fig3_incompatibility.png")
plt.close()


# ============================================================
# Fig 4: Composition Verification (Exp 4)
# ============================================================
print("Fig 4: Composition...")
fig, ax = plt.subplots(figsize=(5, 4))
methods_c = ['OWL\n(OntA2A)', 'LLM\nVerification']
accs = [comp_data['OWL_accuracy'], comp_data['LLM_accuracy']]
bars = ax.bar(methods_c, accs, color=['#66BB6A', '#FFB74D'], width=0.4, edgecolor='black', linewidth=0.5)
ax.set_ylabel('Accuracy')
ax.set_title('Composition Feasibility Verification')
ax.set_ylim(0, 1.1)
ax.bar_label(bars, fmt='%.2f', fontsize=11, padding=3)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/fig4_composition.pdf")
plt.savefig("results/figures/fig4_composition.png")
plt.close()


# ============================================================
# Fig 5: Formalization Accuracy (Exp 5) — 双指标
# ============================================================
print("Fig 5: Formalization...")
fig, ax = plt.subplots(figsize=(8, 4))
dims = df5['dimension'].str.replace('_', '\n')
x = np.arange(len(dims))
w = 0.35
b1 = ax.bar(x - w/2, df5['accuracy'], w, label='Strict Accuracy (Jaccard≥0.5)', color='#1976D2')
b2 = ax.bar(x + w/2, df5['avg_jaccard'], w, label='Avg Jaccard Similarity', color='#66BB6A')
ax.set_xticks(x)
ax.set_xticklabels(dims, fontsize=9)
ax.set_ylabel('Score')
ax.set_title('Auto-Formalization Quality by Dimension')
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.bar_label(b1, fmt='%.2f', fontsize=8, padding=2)
ax.bar_label(b2, fmt='%.2f', fontsize=8, padding=2)
plt.tight_layout()
plt.savefig("results/figures/fig5_formalization.pdf")
plt.savefig("results/figures/fig5_formalization.png")
plt.close()


# ============================================================
# Fig 6: SHACL Violations (Exp 6)
# ============================================================
print("Fig 6: SHACL...")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

sev = shacl_data['violations']['by_severity']
ax = axes[0]
bars = ax.bar(list(sev.keys()), list(sev.values()), color=['#EF5350', '#FFB74D', '#42A5F5'], width=0.5)
ax.set_ylabel('Count')
ax.set_title('(a) By Severity')
ax.bar_label(bars, fontsize=10, padding=3)
ax.grid(axis='y', alpha=0.3)

shapes = shacl_data['violations']['by_shape']
ax2 = axes[1]
names = [s.replace('Shape', '').replace('Agent', '') for s in shapes.keys()]
vals = list(shapes.values())
si = np.argsort(vals)[::-1]
bars = ax2.barh([names[i] for i in si], [vals[i] for i in si], color='#7B1FA2', height=0.6)
ax2.set_xlabel('Count')
ax2.set_title('(b) By SHACL Shape')
ax2.bar_label(bars, fontsize=9, padding=3)
ax2.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig("results/figures/fig6_shacl.pdf")
plt.savefig("results/figures/fig6_shacl.png")
plt.close()


# ============================================================
# Fig 7: Confidence vs Accuracy (Exp 7)
# ============================================================
print("Fig 7: Confidence...")
details = conf_data.get('details', [])
if details:
    fig, ax = plt.subplots(figsize=(6, 5))
    confs = [d['overall_confidence'] for d in details]
    accs7 = [np.mean(list(d['dim_accuracy'].values())) for d in details]
    ax.scatter(confs, accs7, c='#1976D2', s=60, alpha=0.7, edgecolors='black', linewidth=0.5)
    if len(confs) > 2:
        z = np.polyfit(confs, accs7, 1)
        p = np.poly1d(z)
        xl = np.linspace(min(confs), max(confs), 100)
        ax.plot(xl, p(xl), '--', color='#D32F2F', linewidth=1.5)
        r, pv = stats.pearsonr(confs, accs7)
        ax.text(0.05, 0.95, f'r={r:.3f}, p={pv:.3f}', transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_xlabel('Grounding Confidence')
    ax.set_ylabel('Annotation Accuracy')
    ax.set_title('Confidence vs Accuracy')
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/fig7_confidence.pdf")
    plt.savefig("results/figures/fig7_confidence.png")
    plt.close()


# ============================================================
# LaTeX Tables
# ============================================================
print("\nGenerating LaTeX tables...")

# Table 1: Discovery
tex = "\\begin{table}[t]\n\\centering\n\\caption{Agent Discovery Performance (Retrieval Only)}\n\\label{tab:discovery}\n"
tex += "\\begin{tabular}{llccccc}\n\\toprule\nMethod & Category & P@1 & P@3 & P@5 & R@5 & MRR \\\\\n\\midrule\n"
for _, r in df1.iterrows():
    tex += f"{r['Method']} & {r['Category']} & {r['P@1']:.3f} & {r['P@3']:.3f} & {r['P@5']:.3f} & {r['R@5']:.3f} & {r['MRR']:.3f} \\\\\n"
tex += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
with open("results/tables/table1_discovery.tex", "w") as f:
    f.write(tex)

# Table 2: Pipeline (核心表)
tex2 = "\\begin{table}[t]\n\\centering\n\\caption{End-to-End Pipeline Comparison (Same SBERT Discovery + Different Verification)}\n\\label{tab:pipeline}\n"
tex2 += "\\begin{tabular}{llccccc}\n\\toprule\nPipeline & Category & P@1 & P@3 & P@5 & R@5 & MRR \\\\\n\\midrule\n"
for _, r in df2.iterrows():
    m = r['Pipeline']
    if 'OntA2A' in m:
        m = '\\textbf{' + m + '}'
    tex2 += f"{m} & {r['Category']} & {r['P@1']:.3f} & {r['P@3']:.3f} & {r['P@5']:.3f} & {r['R@5']:.3f} & {r['MRR']:.3f} \\\\\n"
tex2 += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
with open("results/tables/table2_pipeline.tex", "w") as f:
    f.write(tex2)

# Table 3: Incompatibility
tex3 = "\\begin{table}[t]\n\\centering\n\\caption{Incompatibility Detection Performance}\n\\label{tab:incompatibility}\n"
tex3 += "\\begin{tabular}{lcccccc}\n\\toprule\nMethod & Prec & Rec & F1 & FNR & FPR \\\\\n\\midrule\n"
for _, r in df3.iterrows():
    m = r['Method']
    if 'OntA2A' in m:
        m = '\\textbf{' + m + '}'
    tex3 += f"{m} & {r['Precision']:.3f} & {r['Recall']:.3f} & {r['F1']:.3f} & {r['FNR']:.3f} & {r['FPR']:.3f} \\\\\n"
tex3 += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
with open("results/tables/table3_incompatibility.tex", "w") as f:
    f.write(tex3)

print("  Saved 3 LaTeX tables")


# ============================================================
# Fig 8: Ablation Study (Exp 9)
# ============================================================
print("Fig 8: Ablation...")
try:
    df9 = pd.read_csv("results/tables/exp9_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors_abl = ['#90CAF9', '#FFB74D', '#CE93D8', '#66BB6A']

    for idx, cat in enumerate(['exact', 'subsumption']):
        ax = axes[idx]
        sub = df9[df9['Category'] == cat]
        configs = sub['Config'].tolist()
        x = np.arange(len(configs))
        w = 0.3
        b1 = ax.bar(x - w/2, sub['P@1'], w, label='P@1', color='#1976D2')
        b2 = ax.bar(x + w/2, sub['MRR'], w, label='MRR', color='#D32F2F')
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace('SBERT + ', '+').replace('SBERT only', 'No verify')
                            for c in configs], rotation=20, ha='right', fontsize=8)
        ax.set_ylabel('Score')
        ax.set_title(f'Ablation: {cat.capitalize()} Match')
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        ax.bar_label(b1, fmt='%.2f', fontsize=7, padding=2)
        ax.bar_label(b2, fmt='%.2f', fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig("results/figures/fig8_ablation.pdf")
    plt.savefig("results/figures/fig8_ablation.png")
    plt.close()
except Exception as e:
    print(f"  Ablation figure skipped: {e}")


# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("PAPER-READY SUMMARY")
print("=" * 60)
print(f"Dataset: 80 synthetic + 10 real = 90 Agent Cards")
print(f"Test scenarios: 139 total")
print(f"\nExp 2 (Pipeline) — OntA2A vs SBERT-only:")
for _, r in df2.iterrows():
    if 'OntA2A' in r['Pipeline'] or 'only' in r['Pipeline']:
        print(f"  {r['Pipeline']} {r['Category']}: MRR={r['MRR']:.3f}")
print(f"\nExp 3 (Incompatibility) — OntA2A:")
owl_row = df3[df3['Method'].str.contains('OntA2A')]
if not owl_row.empty:
    r = owl_row.iloc[0]
    print(f"  F1={r['F1']:.3f}, FNR={r['FNR']:.3f}")
print(f"\nExp 4 (Composition): OWL={comp_data['OWL_accuracy']:.2f}, LLM={comp_data['LLM_accuracy']:.2f}")
print("=" * 60)
