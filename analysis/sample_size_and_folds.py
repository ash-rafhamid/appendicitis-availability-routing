"""Sample-size context (Riley et al. 2020 criteria) and outer-fold variability.

Run with the pinned study environment:  python sample_size_and_folds.py
"""
from pathlib import Path
import json
import math
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
STUDY = REPO / 'study'
OUT = HERE.parent / 'results'
sys.path.insert(0, str(STUDY))
import engine  # noqa: E402
import legacy_components as legacy  # noqa: E402


def riley(n_params, prevalence, r2cs, shrink=0.9, delta=0.05, margin=0.05):
    lnl0 = prevalence * math.log(prevalence) + (1 - prevalence) * math.log(1 - prevalence)
    max_r2 = 1 - math.exp(2 * lnl0)
    n1 = n_params / ((shrink - 1) * math.log(1 - r2cs / shrink))
    s2 = r2cs / (r2cs + delta * max_r2)
    n2 = n_params / ((s2 - 1) * math.log(1 - r2cs / s2))
    n3 = (1.96 / margin) ** 2 * prevalence * (1 - prevalence)
    return dict(max_r2cs=max_r2, criterion1_shrinkage=math.ceil(n1),
                criterion2_optimism=math.ceil(n2), criterion3_intercept=math.ceil(n3),
                required=math.ceil(max(n1, n2, n3)))


def main():
    frame, x, y, config = engine.sources()
    rows = []
    prev = float(y.mean())
    lnl0 = prev * math.log(prev) + (1 - prev) * math.log(1 - prev)
    max_r2 = 1 - math.exp(2 * lnl0)
    for branch in ['full', 'clinical']:
        cols = config['branches'][branch]
        ctx = legacy.SelectionContext(x[cols], y, 0)
        p = int(np.asarray(ctx.encoded).shape[1])
        for label, r2 in [('conservative default: 15% of maximum', 0.15 * max_r2),
                          ('optimistic: 40% of maximum', 0.40 * max_r2)]:
            rows.append(dict(branch=branch, source_predictors=len(cols), encoded_parameters=p,
                             anticipated_r2cs=label, r2cs=r2, available_n=len(y),
                             events=int(y.sum()), **riley(p, prev, r2)))
    pd.DataFrame(rows).to_csv(OUT / 'sample_size_riley.csv', index=False)

    folds = pd.read_csv(REPO / 'predictions/outer_fold_metrics.csv')
    keep = {'tuned__gate_selected_vote': 'Selected gate',
            'tuned__clinical_selected_vote': 'Clinical branch alone',
            'tuned__full_selected_vote': 'Full branch alone',
            'tuned__gate_all5_soft': 'All-five soft gate',
            'tuned__ordinary_same10_soft': 'Ordinary soft vote',
            'tuned__ordinary_same10_stack': 'Stacking'}
    f = folds[folds.procedure.isin(keep)].copy()
    f['procedure'] = f.procedure.map(keep)
    summary = []
    for name, g in f.groupby('procedure', sort=False):
        row = dict(procedure=name, folds=len(g))
        for m in ['accuracy', 'balanced_accuracy', 'sensitivity', 'specificity', 'auroc']:
            row[m + '_mean'] = g[m].mean()
            row[m + '_sd'] = g[m].std(ddof=1)
            row[m + '_min'] = g[m].min()
            row[m + '_max'] = g[m].max()
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT / 'outer_fold_variability.csv', index=False)

    ext_neg, ext_pos = 71, 230
    # Hanley and McNeil standard error at the observed external AUROC of the selected gate
    a = 0.837
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = math.sqrt((a * (1 - a) + (ext_pos - 1) * (q1 - a * a) + (ext_neg - 1) * (q2 - a * a))
                   / (ext_pos * ext_neg))
    spec_hw = 1.96 * math.sqrt(0.493 * 0.507 / ext_neg)
    json.dump(dict(external_events=ext_pos, external_non_events=ext_neg,
                   rule_of_thumb='at least 100 events and 100 non-events (Collins et al. 2016)',
                   auroc_se_hanley_mcneil=se, auroc_95ci_halfwidth=1.96 * se,
                   specificity_95ci_halfwidth=spec_hw),
              open(OUT / 'external_precision.json', 'w'), indent=2)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(json.load(open(OUT / 'external_precision.json')))


if __name__ == '__main__':
    main()
