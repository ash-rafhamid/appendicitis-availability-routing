"""Figure for manuscript v3: paired differences, selected gate minus each comparator.

Run with the pinned study environment:  python make_figures.py
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
FIG = HERE.parent / 'figures'
FIG.mkdir(exist_ok=True)
comp = pd.read_csv(RES / 'paired_comparisons_vs_selected_gate.csv')
ORDER = [('Clinical branch alone', 'Clinical branch alone'), ('Full branch alone', 'Full branch alone'),
         ('All-five soft gate', 'All-five soft gate'), ('Ordinary soft vote', 'Ordinary soft vote'),
         ('Stacking', 'Stacking'),
         ('Always predict appendicitis (development majority)', 'Predict all appendicitis')]
COL = {'Internal': '#8a8f94', 'External': '#0f6e7c'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                     'font.size': 9})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True)
for ax, (metric, title) in zip(axes, [('accuracy', 'a  Accuracy'),
                                      ('balanced_accuracy', 'b  Balanced accuracy')]):
    for j, (key, label) in enumerate(ORDER):
        for k, cohort in enumerate(['Internal', 'External']):
            r = comp[(comp.cohort == cohort) & (comp.B == key)].iloc[0]
            yv = j + (0.17 if cohort == 'Internal' else -0.17)
            d, lo, hi = 100 * r[metric + '_diff'], 100 * r[metric + '_low'], 100 * r[metric + '_high']
            ax.plot([lo, hi], [yv, yv], color=COL[cohort], lw=1.4)
            ax.plot(d, yv, 'o', color=COL[cohort], ms=4.2,
                    label=cohort + (' (Regensburg)' if cohort == 'Internal' else ' (Düsseldorf)')
                    if j == 0 else None)
    ax.axvline(0, color='black', lw=.8)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=10)
    ax.set_xlabel('Selected gate minus comparator (percentage points)')
    ax.grid(axis='x', color='#e5e5e5', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_yticks(range(len(ORDER)))
axes[0].set_yticklabels([label for _, label in ORDER])
axes[0].invert_yaxis()
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(FIG / 'figure3_paired_differences.png', dpi=350)
print('saved')
