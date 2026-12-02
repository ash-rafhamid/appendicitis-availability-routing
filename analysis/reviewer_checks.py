"""Reviewer checks on the frozen predictions of the 12-family availability-gate study.

Nothing here retrains or reselects the study models. It reads the saved outer-fold and
final predictions in predictions/ and writes tables to results/.
All analyses are post hoc and exploratory on repeatedly examined cohorts.

Run:  python reviewer_checks.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PRED = REPO / 'predictions'
DATA = REPO / 'study/data'
OUT = HERE.parent / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20261127
BOOT = 2000

PROCEDURES = {
    'Selected gate': 'tuned__gate_selected_vote',
    'Clinical branch alone': 'tuned__clinical_selected_vote',
    'Full branch alone': 'tuned__full_selected_vote',
    'All-five soft gate': 'tuned__gate_all5_soft',
    'Ordinary soft vote': 'tuned__ordinary_same10_soft',
    'Stacking': 'tuned__ordinary_same10_stack',
}
MAIN = 'Selected gate'


def load():
    dev = pd.read_csv(DATA / 'development.csv')
    ext = pd.read_csv(DATA / 'hospital_test_features.csv')
    lab = pd.read_csv(DATA / 'hospital_test_labels.csv')
    assert list(lab.record_key) == list(ext.record_key)
    ext['appendicitis'] = lab.appendicitis.to_numpy()
    sc, lb, fold = [], [], []
    for k in range(5):
        s = pd.read_csv(PRED / f'outer{k}_scores_frozen.csv')
        l = pd.read_csv(PRED / f'outer{k}_labels_frozen.csv')
        assert list(s.row_id) == list(l.row_id)
        sc.append(s)
        lb.append(l)
        fold.append(pd.DataFrame({'row_id': s.row_id, 'fold': k}))
    sc = pd.concat(sc).sort_values('row_id').reset_index(drop=True)
    lb = pd.concat(lb).sort_values('row_id').reset_index(drop=True)
    fold = pd.concat(fold).sort_values('row_id').reset_index(drop=True)
    assert list(sc.row_id) == list(range(len(dev)))
    es = pd.read_csv(PRED / 'final_scores_frozen.csv')
    el = pd.read_csv(PRED / 'final_labels_frozen.csv')
    assert list(es.row_id) == list(range(len(ext)))
    dev['fold'] = fold.fold.to_numpy()
    return {'Internal': (dev, sc, lb), 'External': (ext, es, el)}


def metrics(y, pred, score=None):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    div = lambda a, b: a / b if b else np.nan
    rec, spec = div(tp, tp + fn), div(tn, tn + fp)
    out = dict(n=len(y), tp=tp, tn=tn, fp=fp, fn=fn, accuracy=div(tp + tn, len(y)),
               precision=div(tp, tp + fp), recall=rec, specificity=spec,
               balanced_accuracy=(rec + spec) / 2, f1=div(2 * tp, 2 * tp + fp + fn),
               npv=div(tn, tn + fn))
    out['auroc'] = (roc_auc_score(y, score) if score is not None and len(set(y)) == 2
                    else np.nan)
    return out


def strata_indices(y, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(BOOT):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def paired(y, pa, pb, sa, sb):
    """Differences A minus B with diagnosis-stratified paired bootstrap and exact McNemar."""
    names = ['accuracy', 'recall', 'specificity', 'balanced_accuracy', 'auroc']
    a, b = metrics(y, pa, sa), metrics(y, pb, sb)
    draws = {m: [] for m in names}
    rng = np.random.default_rng(SEED)
    for idx in strata_indices(y, rng):
        x = metrics(y[idx], pa[idx], None if sa is None else sa[idx])
        z = metrics(y[idx], pb[idx], None if sb is None else sb[idx])
        for m in names:
            draws[m].append(x[m] - z[m])
    row = {}
    for m in names:
        d = a[m] - b[m]
        row[m + '_diff'] = d
        if np.isnan(d):
            row[m + '_low'] = row[m + '_high'] = np.nan
        else:
            row[m + '_low'], row[m + '_high'] = np.percentile(draws[m], [2.5, 97.5])
    for label, mask in [('all', np.ones(len(y), bool)), ('positives', y == 1),
                        ('negatives', y == 0)]:
        ca, cb = (pa == y)[mask], (pb == y)[mask]
        only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        n = only_a + only_b
        row[f'{label}_only_A_correct'] = only_a
        row[f'{label}_only_B_correct'] = only_b
        row[f'{label}_mcnemar_exact_p'] = binomtest(only_a, n, .5).pvalue if n else 1.0
    return row


def auc_ci(y, s):
    rng = np.random.default_rng(SEED)
    v = [roc_auc_score(y[i], s[i]) for i in strata_indices(y, rng)]
    return tuple(np.percentile(v, [2.5, 97.5]))


def prop_ci(y, pred, name):
    rng = np.random.default_rng(SEED)
    v = [metrics(y[i], pred[i])[name] for i in strata_indices(y, rng)]
    return tuple(np.percentile(v, [2.5, 97.5]))


def reference_rules(cohorts):
    """Two no-model rules. Everything they use comes from development labels only."""
    dev = cohorts['Internal'][0]
    rec = dev.AppendixDiameter.notna().to_numpy()
    y = dev.appendicitis.to_numpy(int)
    out = {}
    # internal: learn the majority from the four training folds
    always = np.zeros(len(y), int)
    route = np.zeros(len(y), int)
    for k in range(5):
        tr, te = (dev.fold != k).to_numpy(), (dev.fold == k).to_numpy()
        always[te] = int(y[tr].mean() > .5)
        for flag in [True, False]:
            route[te & (rec == flag)] = int(y[tr & (rec == flag)].mean() > .5)
    out['Internal'] = {'Always predict appendicitis (development majority)': always,
                       'Availability only (route majority, no model)': route}
    ext = cohorts['External'][0]
    erec = ext.AppendixDiameter.notna().to_numpy()
    always = np.full(len(ext), int(y.mean() > .5))
    route = np.where(erec, int(y[rec].mean() > .5), int(y[~rec].mean() > .5))
    out['External'] = {'Always predict appendicitis (development majority)': always,
                       'Availability only (route majority, no model)': route}
    return out


def main():
    cohorts = load()
    rules = reference_rules(cohorts)
    perf, comp, routes = [], [], []
    for cohort, (frame, scores, labels) in cohorts.items():
        y = frame.appendicitis.to_numpy(int)
        rec = frame.AppendixDiameter.notna().to_numpy()
        preds = {n: (labels[k].to_numpy(int), scores[k].to_numpy(float))
                 for n, k in PROCEDURES.items()}
        for n, p in rules[cohort].items():
            preds[n] = (p, None)
        for n, (p, s) in preds.items():
            row = dict(cohort=cohort, procedure=n, **metrics(y, p, s))
            for m in ['accuracy', 'recall', 'specificity', 'balanced_accuracy']:
                row[m + '_low'], row[m + '_high'] = prop_ci(y, p, m)
            if s is not None:
                row['auroc_low'], row['auroc_high'] = auc_ci(y, s)
            perf.append(row)
        pa, sa = preds[MAIN]
        for n, (pb, sb) in preds.items():
            if n == MAIN:
                continue
            comp.append(dict(cohort=cohort, A=MAIN, B=n,
                             **paired(y, pa, pb, sa if sb is not None else None, sb)))
        for route_name, mask in [('Diameter recorded', rec), ('Diameter missing', ~rec),
                                 ('All patients', np.ones(len(y), bool))]:
            for n in [MAIN, 'Clinical branch alone', 'Full branch alone',
                      'Always predict appendicitis (development majority)']:
                p, s = preds[n]
                routes.append(dict(cohort=cohort, route=route_name, procedure=n,
                                   prevalence=y[mask].mean(),
                                   **metrics(y[mask], p[mask], None if s is None else s[mask])))
    pd.DataFrame(perf).to_csv(OUT / 'performance_with_reference_rules.csv', index=False)
    pd.DataFrame(comp).to_csv(OUT / 'paired_comparisons_vs_selected_gate.csv', index=False)
    pd.DataFrame(routes).to_csv(OUT / 'route_specific_performance.csv', index=False)
    clinical_scores(cohorts)
    json.dump({'bootstrap': BOOT, 'seed': SEED,
               'interval': 'percentile, diagnosis-stratified, fixed predictions (no refitting)',
               'multiplicity': 'none; all p values are unadjusted and exploratory'},
              open(OUT / 'analysis_settings.json', 'w'), indent=2)
    print('done')


def clinical_scores(cohorts):
    names = {'Alvarado score': ('AlvaradoScore', [5, 7]),
             'Pediatric Appendicitis Score': ('PediatricAppendicitisScore', [6, 7])}
    dev = cohorts['Internal'][0]
    cut_rows, auc_rows = [], []
    for label, (col, published) in names.items():
        d = dev[dev[col].notna()]
        values = sorted(d[col].unique())
        acc = [((d[col] >= t).astype(int) == d.appendicitis).mean() for t in values]
        derived = float(values[int(np.argmax(acc))])  # first (lowest) maximum
        for cohort, (frame, scores, labels) in cohorts.items():
            have = frame[col].notna().to_numpy()
            y = frame.appendicitis.to_numpy(int)[have]
            s = frame[col].to_numpy(float)[have]
            gp = labels[PROCEDURES[MAIN]].to_numpy(int)[have]
            gs = scores[PROCEDURES[MAIN]].to_numpy(float)[have]
            pr = paired(y, gp, (s >= derived).astype(int), gs, s)
            lo, hi = auc_ci(y, s)
            auc_rows.append(dict(cohort=cohort, score=label, n_with_score=int(have.sum()),
                                 n_missing=int((~have).sum()), score_auroc=roc_auc_score(y, s),
                                 score_auroc_low=lo, score_auroc_high=hi,
                                 gate_auroc_same_patients=roc_auc_score(y, gs),
                                 auroc_diff_gate_minus_score=pr['auroc_diff'],
                                 diff_low=pr['auroc_low'], diff_high=pr['auroc_high']))
            cuts = [(t, 'published cutoff') for t in published]
            cuts.append((derived, 'cutoff chosen on all Regensburg for accuracy'))
            for t, source in cuts:
                p = (s >= t).astype(int)
                cmpg = paired(y, gp, p, None, None)
                cut_rows.append(dict(cohort=cohort, score=label, cutoff=t, cutoff_source=source,
                                     **metrics(y, p),
                                     gate_accuracy_same_patients=(gp == y).mean(),
                                     gate_recall_same_patients=metrics(y, gp)['recall'],
                                     gate_specificity_same_patients=metrics(y, gp)['specificity'],
                                     **{k: v for k, v in cmpg.items() if not k.startswith('auroc')}))
    pd.DataFrame(auc_rows).to_csv(OUT / 'clinical_score_auroc.csv', index=False)
    pd.DataFrame(cut_rows).to_csv(OUT / 'clinical_score_cutoffs.csv', index=False)


if __name__ == '__main__':
    main()
