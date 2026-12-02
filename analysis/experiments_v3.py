"""Additional experiments for manuscript v3 (post hoc, exploratory).

A. Soft-scored selected gate: the same selected members, probabilities averaged, from saved
   per-family predictions (no refit). Gives a comparable AUROC for the selected teams.
B. Refits that keep every fold's saved member choice, settings and voting rule (no
   reselection, no tuning):
     B0 control (must reproduce the saved predictions)
     B1 no missingness indicators in either branch (indicator columns set to zero)
     B2 training without the 82 Regensburg appendicitis cases that were managed
        conservatively (their label relied partly on scores and ultrasound)
C. Saved predictions evaluated by management group (surgical / conservative) and on the
   Regensburg subset whose positive labels were surgically managed.

Run with the pinned study environment:  python experiments_v3.py
"""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
STUDY = REPO / 'study'
PRED = REPO / 'predictions'
OUT = HERE.parent / 'results'
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(HERE))
import engine  # noqa: E402
import legacy_components as legacy  # noqa: E402
from reviewer_checks import metrics  # noqa: E402

KEY = 'tuned__gate_selected_vote'
c = engine.c
ORIGINAL_MIXED = legacy.mixed_transform


def mixed_without_indicators(p, x):
    m = ORIGINAL_MIXED(p, x)
    m[:, len(p['columns']):] = 0.0
    return m


def locks():
    return {plan: json.loads((PRED / f'{plan}_selection_lock.json').read_text())
            for plan in [f'outer{k}' for k in range(5)] + ['final']}


def management():
    dev = pd.read_csv(STUDY / 'data/development.csv')
    ext = pd.read_csv(STUDY / 'data/hospital_test_features.csv')
    raw_d = pd.read_csv(STUDY / 'data/appendicitis-development.csv')
    raw_e = pd.read_csv(STUDY / 'data/appendicitis-external.csv')
    md = raw_d.TreatmentGroupBinar.iloc[dev.source_row_0based].to_numpy()
    me = raw_e.TreatmentGroupBinar.iloc[ext.source_row_0based].to_numpy()
    lab_d = (raw_d.DiagnosisByCriteria.iloc[dev.source_row_0based] == 'appendicitis').to_numpy(int)
    assert (lab_d == dev.appendicitis.to_numpy()).all()
    return md, me


# ---------------------------------------------------------------- A. soft-scored members
def soft_selected():
    rows = []
    lk = locks()
    out = {}
    for plan, lock in lk.items():
        scores = pd.read_csv(PRED / f'{plan}_scores_frozen.csv')
        spec = lock['options'][KEY]
        single = {}
        for name, opt in lock['options'].items():
            if name.startswith('tuned__') and opt['kind'] == 'single':
                single[(opt['branch'], opt['members'][0])] = name
        branch_scores = {}
        for b in ['full', 'clinical']:
            cols = [single[(b, sid)] for sid in spec[b]['members']]
            branch_scores[b] = scores[cols].mean(axis=1).to_numpy()
        out[plan] = (scores.row_id.to_numpy(), branch_scores)
        rows.append(dict(context=plan, full=[single[('full', s)] for s in spec['full']['members']],
                         full_rule=spec['full']['kind'],
                         clinical=[single[('clinical', s)] for s in spec['clinical']['members']],
                         clinical_rule=spec['clinical']['kind']))
    return out, rows


def main():
    frame, x, y, config = engine.sources()
    eframe, ex = engine.external_features(config)
    ey = pd.read_csv(STUDY / 'data/hospital_test_labels.csv').appendicitis.to_numpy(int)
    rec_i = x.AppendixDiameter.notna().to_numpy()
    rec_e = ex.AppendixDiameter.notna().to_numpy()
    md, me = management()
    criteria_only = (md == 'conservative') & (y == 1)
    assert criteria_only.sum() == 82
    lk = locks()
    plans = engine.plans(y)
    results = []

    # ---- A
    soft, team_rows = soft_selected()
    pd.DataFrame(team_rows).to_json(OUT / 'selected_teams_by_context.json', orient='records', indent=1)
    int_soft = np.full(len(y), np.nan)
    for k in range(5):
        ids, bs = soft[f'outer{k}']
        av = rec_i[ids]
        int_soft[ids] = np.where(av, bs['full'], bs['clinical'])
    ids, bs = soft['final']
    ext_soft = np.where(rec_e[ids], bs['full'], bs['clinical'])
    for cohort, yy, s in [('Internal', y, int_soft), ('External', ey, ext_soft)]:
        results.append(dict(experiment='A soft-scored selected members', cohort=cohort,
                            subset='All patients', procedure='Selected gate, members soft-averaged',
                            **metrics(yy, (s > .5).astype(int), s)))

    # ---- B
    def run_variant(name, xv, exv, train_filter):
        tmp = tempfile.mkdtemp()
        runner = engine.Runner(xv, y, config, out=Path(tmp))
        scores = {b: np.full(len(y), np.nan) for b in ['full', 'clinical', 'gate']}
        labels = {b: np.full(len(y), -1) for b in ['full', 'clinical', 'gate']}
        ext_out = {}
        for plan in plans:
            lock = lk[plan['name']]
            ids = np.asarray(plan['train'])
            assert list(ids) == lock['training_ids']
            ids = ids[train_filter[ids]]
            spec = lock['options'][KEY]
            test = xv.iloc[np.asarray(plan['test'])] if plan['test'] else exv
            br = {}
            for b in ['full', 'clinical']:
                vals = [c.predict(runner.fit(ids, b, sid), test) for sid in spec[b]['members']]
                br[b] = c.vote(spec[b]['kind'], np.column_stack([v[0] for v in vals]),
                               np.column_stack([v[1] for v in vals]))
            av = test.AppendixDiameter.notna().to_numpy()
            br['gate'] = (np.where(av, br['full'][0], br['clinical'][0]),
                          np.where(av, br['full'][1], br['clinical'][1]))
            if plan['test']:
                te = np.asarray(plan['test'])
                for b in br:
                    scores[b][te], labels[b][te] = br[b]
            else:
                ext_out = br
        runner.db.close()
        names = {'gate': 'Selected gate', 'full': 'Full branch alone', 'clinical': 'Clinical branch alone'}
        surgical_subset = ~criteria_only
        for b, label in names.items():
            results.append(dict(experiment=name, cohort='Internal', subset='All patients', procedure=label,
                                **metrics(y, labels[b], scores[b])))
            results.append(dict(experiment=name, cohort='Internal',
                                subset='Excluding conservatively managed appendicitis', procedure=label,
                                **metrics(y[surgical_subset], labels[b][surgical_subset],
                                          scores[b][surgical_subset])))
            results.append(dict(experiment=name, cohort='External', subset='All patients', procedure=label,
                                **metrics(ey, ext_out[b][1], ext_out[b][0])))
        return labels['gate'], ext_out['gate'][1]

    every = np.ones(len(y), bool)
    gi, ge = run_variant('B0 control refit', x, ex, every)
    saved_i = np.full(len(y), -1)
    for k in range(5):
        lab = pd.read_csv(PRED / f'outer{k}_labels_frozen.csv')
        saved_i[lab.row_id] = lab[KEY]
    saved_e = pd.read_csv(PRED / 'final_labels_frozen.csv')[KEY].to_numpy()
    assert (gi == saved_i).all() and (ge == saved_e).all(), 'control refit did not reproduce'

    legacy.mixed_transform = mixed_without_indicators
    try:
        run_variant('B1 no missingness indicators', x, ex, every)
    finally:
        legacy.mixed_transform = ORIGINAL_MIXED
    run_variant('B2 trained without conservatively managed appendicitis', x, ex, ~criteria_only)

    # ---- C. saved predictions by management group
    int_s = pd.concat([pd.read_csv(PRED / f'outer{k}_scores_frozen.csv') for k in range(5)]
                      ).sort_values('row_id').reset_index(drop=True)
    int_l = pd.concat([pd.read_csv(PRED / f'outer{k}_labels_frozen.csv') for k in range(5)]
                      ).sort_values('row_id').reset_index(drop=True)
    ext_s = pd.read_csv(PRED / 'final_scores_frozen.csv')
    ext_l = pd.read_csv(PRED / 'final_labels_frozen.csv')
    procs = {'Selected gate': KEY, 'Clinical branch alone': 'tuned__clinical_selected_vote',
             'Full branch alone': 'tuned__full_selected_vote'}
    for cohort, yy, mg, ss, ll in [('Internal', y, md, int_s, int_l), ('External', ey, me, ext_s, ext_l)]:
        for sub, mask in [('Surgically managed', mg == 'surgical'),
                          ('Conservatively managed', mg == 'conservative'),
                          ('Excluding conservatively managed appendicitis',
                           ~((mg == 'conservative') & (yy == 1)))]:
            for label, col in procs.items():
                s, l = ss[col].to_numpy()[mask], ll[col].to_numpy()[mask]
                results.append(dict(experiment='C saved predictions by management', cohort=cohort,
                                    subset=sub, procedure=label,
                                    **metrics(yy[mask], l, s if len(set(yy[mask])) == 2 else None)))
    counts = pd.DataFrame({'cohort': ['Internal'] * 2 + ['External'] * 2,
                           'management': ['surgical', 'conservative'] * 2,
                           'appendicitis': [int(((md == m) & (y == 1)).sum()) for m in ['surgical', 'conservative']]
                           + [int(((me == m) & (ey == 1)).sum()) for m in ['surgical', 'conservative']],
                           'no_appendicitis': [int(((md == m) & (y == 0)).sum()) for m in ['surgical', 'conservative']]
                           + [int(((me == m) & (ey == 0)).sum()) for m in ['surgical', 'conservative']]})
    counts.to_csv(OUT / 'management_by_diagnosis.csv', index=False)
    pd.DataFrame(results).to_csv(OUT / 'experiments_v3.csv', index=False)
    t = pd.DataFrame(results)
    t = t[['experiment', 'cohort', 'subset', 'procedure', 'n', 'tp', 'tn', 'fp', 'fn', 'accuracy',
           'recall', 'specificity', 'balanced_accuracy', 'auroc']]
    for col in ['accuracy', 'recall', 'specificity', 'balanced_accuracy', 'auroc']:
        t[col] = (t[col] * 100).round(1)
    pd.set_option('display.width', 250)
    print(t.to_string(index=False))
    print(counts)


if __name__ == '__main__':
    main()
