# Availability routing in pediatric appendicitis classification

Code, frozen predictions and analysis results for the manuscript
**"Routing by appendix-diameter availability in pediatric appendicitis classification: an
exploratory two-hospital evaluation of full-input and clinical-input ensembles"** (under preparation).

A fixed rule sends a child to a 37-predictor ensemble when appendix diameter was recorded
and to a 22-predictor clinical ensemble otherwise. Ensembles were selected from twelve model
families by nested five-fold cross-validation on 430 Regensburg records; the frozen pipeline
was applied to 301 Düsseldorf records. All results are exploratory: both cohorts had been
examined in earlier experiments (see `results/disclosure_register.csv`).

This is research code. It is **not** a medical device and must not be used for patient care.

## Contents

| Folder | What it holds |
| --- | --- |
| `study/` | Original training engine (`engine.py`, `paper_components.py`, `legacy_components.py`), the protocol written before fitting (`protocol.md`), pinned requirements, prepared and raw data (`data/`) and the frozen final models (`frozen/`) |
| `predictions/` | Saved held-out predictions, labels, fold assignments and selection locks for the five outer folds and the final fit; the parameter registry; outer-fold metrics |
| `analysis/` | Scripts for every analysis added after the main run |
| `results/` | All tables reported in the manuscript, as CSV/JSON |
| `figures/` | Figure produced by `analysis/make_figures.py` |

## Reproduce

Python 3.12 with the versions in `study/requirements.txt`:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate elsewhere
pip install -r study/requirements.txt
cd analysis
python reviewer_checks.py          # reference rules, paired comparisons, routes, clinical scores
python data_sensitivity.py         # temperature and white-cell corrections
python experiments_v3.py           # soft scoring, no missingness indicators, label definition
python sample_size_and_folds.py    # sample-size context and outer-fold spread
python make_figures.py             # paired-difference figure
```

These scripts use the saved predictions and selection locks; refits reuse each fold's saved
members, settings and voting rules, and `experiments_v3.py` checks that a control refit
reproduces every saved decision. Rerunning `study/engine.py` repeats the full training
(6,660 inner fits) into a new `study/results/` folder; package or hardware differences may
change fitted output, so the frozen predictions remain the reference.

Only load `study/frozen/final_models.joblib` from a trusted copy of this repository. Its
SHA256 is `c180071b0149833db0f3353d70ccee3fc835ff707b384f8dfda04bcb35b84ca7`.

## Data

The patient data are the publicly released paired datasets of Marcinkevičs et al. (2025),
*External validation of predictive models for diagnosis, management and severity of pediatric
appendicitis*, Frontiers in Pediatrics 13:1587488, https://doi.org/10.3389/fped.2025.1587488,
obtained from https://github.com/i6092467/pediatric-appendicitis-ml-ext . They are
redistributed here unchanged in `study/data/appendicitis-development.csv` and
`appendicitis-external.csv`, with prepared copies, under the original **CC BY-NC 4.0** licence
(https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use with attribution to the
original investigators. Two documented corrections are applied in preparation only (one
temperature 26.9 → 36.9 °C; 25 external white-cell counts divided by 1,000).

## Licence

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0, as set by the original data authors.
