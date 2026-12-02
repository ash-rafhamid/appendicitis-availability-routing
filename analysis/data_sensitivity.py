"""Sensitivity of the selected gate to the two inherited data corrections.

1. Temperature: one Regensburg value 26.9 was changed to 36.9 before modelling.
   The selected gate's saved member and voting choices are kept; only the member models
   are refitted on the same training rows, with the value left at 26.9 or set missing.
   Selection and tuning are NOT repeated. A control refit with 36.9 must reproduce the
   saved predictions.
2. White-cell count: 25 Duesseldorf values above 1000 were divided by 1000. The saved
   final model is applied to the uncorrected values and to missing values (no refit).

Requires the pinned environment in study/requirements.txt.
Run:  python data_sensitivity.py
"""
from pathlib import Path
import sys
import tempfile
import json
import numpy as np
import pandas as pd
import joblib

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
STUDY = REPO / 'study'
PRED = REPO / 'predictions'
OUT = HERE.parent / 'results'
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(HERE))
import engine  # noqa: E402
from reviewer_checks import metrics  # noqa: E402

KEY = 'tuned__gate_selected_vote'
c = engine.c


def raw_values():
    d = pd.read_csv(STUDY / 'data/appendicitis-development.csv')
    e = pd.read_csv(STUDY / 'data/appendicitis-external.csv')
    return d, e


def gate_predict(runner, ids, test, lock):
    """Refit only the members of the selected gate and apply the saved combining rule."""
    spec = lock['options'][KEY]
    out = {}
    for branch in ['full', 'clinical']:
        part = spec[branch]
        values = [c.predict(runner.fit(ids, branch, sid), test) for sid in part['members']]
        out[branch] = c.vote(part['kind'], np.column_stack([v[0] for v in values]),
                             np.column_stack([v[1] for v in values]))
    available = test.AppendixDiameter.notna().to_numpy()
    score = np.where(available, out['full'][0], out['clinical'][0])
    label = np.where(available, out['full'][1], out['clinical'][1])
    return score, label.astype(int)


def main():
    frame, x, y, config = engine.sources()
    eframe, ex = engine.external_features(config)
    ey = pd.read_csv(STUDY / 'data/hospital_test_labels.csv').appendicitis.to_numpy(int)
    raw_dev, raw_ext = raw_values()

    t_rows = np.flatnonzero((raw_dev.BodyTemp < 30).to_numpy())
    w_rows = np.flatnonzero((raw_ext.WBCCount > 1000).to_numpy())
    assert len(t_rows) == 1 and len(w_rows) == 25
    assert np.allclose(x.BodyTemp.iloc[t_rows], 36.9)
    assert np.allclose(ex.WBCCount.iloc[w_rows], raw_ext.WBCCount.iloc[w_rows] / 1000)

    saved_final = pd.read_csv(PRED / 'final_labels_frozen.csv')[KEY].to_numpy(int)
    saved_final_score = pd.read_csv(PRED / 'final_scores_frozen.csv')[KEY].to_numpy(float)
    rows, notes = [], {}

    def record(cohort, scenario, y_true, score, label, base_label, base_score):
        rows.append(dict(cohort=cohort, scenario=scenario, **metrics(y_true, label, score),
                         predictions_changed=int((label != base_label).sum()),
                         max_abs_score_change=float(np.max(np.abs(score - base_score)))))

    # ---- temperature: refit selected members for each outer fold and the final fit ----
    variants = {'Control refit, temperature 36.9 (as in paper)': 36.9,
                'Temperature left at 26.9': 26.9,
                'Temperature set to missing': np.nan}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        plans = engine.plans(y)
        for name, value in variants.items():
            xv = x.copy()
            xv.loc[xv.index[t_rows], 'BodyTemp'] = value
            runner = engine.Runner(xv, y, config, out=Path(tmp) / str(len(rows)))
            int_score = np.full(len(y), np.nan)
            int_label = np.full(len(y), -1)
            base_int = np.full(len(y), -1)
            base_int_score = np.full(len(y), np.nan)
            for plan in plans:
                lock = json.loads((PRED / f"{plan['name']}_selection_lock.json").read_text())
                ids = np.asarray(plan['train'])
                assert list(ids) == lock['training_ids']
                if plan['test']:
                    te = np.asarray(plan['test'])
                    s, l = gate_predict(runner, ids, xv.iloc[te], lock)
                    int_score[te], int_label[te] = s, l
                    lab = pd.read_csv(PRED / f"{plan['name']}_labels_frozen.csv")
                    sco = pd.read_csv(PRED / f"{plan['name']}_scores_frozen.csv")
                    assert list(lab.row_id) == list(te)
                    base_int[te] = lab[KEY]
                    base_int_score[te] = sco[KEY]
                else:
                    s, l = gate_predict(runner, ids, ex, lock)
                    record('External', name, ey, s, l, saved_final, saved_final_score)
            record('Internal', name, y, int_score, int_label, base_int, base_int_score)
            runner.db.close()

    # ---- white-cell count: saved final model, no refit ----
    saved = joblib.load(STUDY / 'frozen/final_models.joblib')

    def apply(frame_):
        values = {k: c.predict(m, frame_) for k, m in saved['models'].items()
                  if k.split('__')[1] in
                  saved['lock']['options'][KEY][k.split('__')[0]]['members']}
        spec = saved['lock']['options'][KEY]
        out = {}
        for b in ['full', 'clinical']:
            keys = [b + '__' + sid for sid in spec[b]['members']]
            out[b] = c.vote(spec[b]['kind'], np.column_stack([values[k][0] for k in keys]),
                            np.column_stack([values[k][1] for k in keys]))
        av = frame_.AppendixDiameter.notna().to_numpy()
        return (np.where(av, out['full'][0], out['clinical'][0]),
                np.where(av, out['full'][1], out['clinical'][1]).astype(int))

    for name, values in [('Saved model, corrected white-cell count (as in paper)', None),
                         ('Saved model, 25 white-cell values uncorrected',
                          raw_ext.WBCCount.iloc[w_rows].to_numpy()),
                         ('Saved model, 25 white-cell values set to missing', np.nan)]:
        xv = ex.copy()
        if values is not None:
            xv['WBCCount'] = xv.WBCCount.astype(float)
            xv.loc[xv.index[w_rows], 'WBCCount'] = values
        s, l = apply(xv)
        record('External', name, ey, s, l, saved_final, saved_final_score)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'data_correction_sensitivity.csv', index=False)
    notes['temperature_row_index_development'] = int(t_rows[0])
    notes['n_wbc_rows_external'] = int(len(w_rows))
    notes['uncorrected_wbc_range'] = [float(raw_ext.WBCCount.iloc[w_rows].min()),
                                      float(raw_ext.WBCCount.iloc[w_rows].max())]
    notes['wbc_rows_diameter_recorded'] = int(ex.AppendixDiameter.iloc[w_rows].notna().sum())
    (OUT / 'data_correction_notes.json').write_text(json.dumps(notes, indent=2))
    print(table[['cohort', 'scenario', 'tp', 'tn', 'fp', 'fn', 'accuracy', 'auroc',
                 'predictions_changed', 'max_abs_score_change']].to_string(index=False))
    print(notes)


if __name__ == '__main__':
    main()
