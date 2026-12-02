# Twelve-family comparison and tuning on the original 430 patients

Specified before any new fitting for this study on 23 October 2026 (Asia/Dhaka).
The user requested model-family comparison and hyperparameter tuning, internal
testing results on the 430-patient dataset, and a separate external-validation
report on the 301-patient dataset. Both cohorts have already been examined in
earlier project experiments. This is an exploratory follow-up; selecting the
430 release after inspecting earlier hospital results is itself part of that
exploratory history. No new result is fresh external confirmation.

## Data and fixed input groups

Use the exact pinned original CSV files from the paired hospital repository:
430 Regensburg patients (246 positive, 184 negative) and 301 Duesseldorf patients
(230 positive, 71 negative). Target DiagnosisByCriteria: appendicitis=1 and
noAppendicitis=0. Do not merge the hospitals or append the overlapping larger
Regensburg release. Keep the original full37 and clinical22 input groups from
the earlier 430 study, with all other outcomes and TissuePerfusion excluded.
Clinical22 contains demographics, symptoms, examination and laboratory values;
it excludes all 13 ultrasound fields and both aggregate clinical scores. These
are predefined groups, not learned feature selection. The larger 780-record
study used different 34/21 harmonization groups and is not a controlled
training-size comparison with this study.

Apply only the same fixed source-code corrections as the historical 430 study:
the original development temperature typo 26.9 is corrected to 36.9, and
external WBC values over 1000 are divided by 1000. Record original hashes and
correction counts. Preserve raw files and original row order in the package.
Missing diameter does not establish absence of disease or absence of every
other ultrasound measurement. Excluding both clinical scores in the fallback
is a design choice: those scores do not require ultrasound. The target partly
depends on scores/diameter in conservatively managed cases, and some inputs
occur after observation. This limits interpretation as independent admission
diagnosis or prospective clinical utility.

## Validation and preprocessing

Use five stratified outer folds (seed20261021+201). Each outer round has 344
development/training patients and 86 held-out test patients. Model/parameter/
ensemble selection uses five stratified inner folds (seed+11) inside those344:
inner learning uses275 or276 patients, validation69 or68. Each patient has
exactly one enclosing outer-test prediction. Report these as internal TEST
results, not training accuracy. Give pooled outer metrics and five-fold mean/SD.

Within each inner training split fit numeric median imputation and scaling,
categorical mode imputation/ordinal and one-hot encoding, with input missingness
flags. Nothing is fitted on inner validation, outer test or external patients.
Both input branches train on all patients in their relevant training split;
routing is applied only at prediction. The gate uses raw diameter availability
before imputation: recorded -> full37; missing -> clinical22.

## Models, tuning and voting

Compare the same12 families: logistic regression, decision tree, SVM, KNN,
Gaussian NB, Bernoulli NB, RF, gradient boosting, AdaBoost, ExtraTrees, XGBoost
and MLP. Reuse the complete source-paper grids and reference settings plus the
18 bounded earlier regularization specifications for RF/XGBoost. The exact
deduplicated111 specifications per branch are recorded in registry.json.
Reference means fixed base-model parameters; tuned means parameters selected
by mean inner accuracy, then AUC, Brier and stable ID. Reference remains
eligible in the tuned search. A different parameter choice need not improve
outside or external testing. GaussianNB has no added tuning grid; label it so.

For each branch independently choose one setting per family and rank families,
take the top5, and compare all26 subsets of2-5 members in both hard and soft
voting (52 branch candidates). All choices occur inside the enclosing training
patients. Report every reference/tuned single-model procedure, selected votes,
all-five/top-two gates, RF/XGBoost gates, matched ordinary votes and stacking.
MLP keeps the registered200-iteration cap; retain convergence warnings. No
balancing, automatic feature selection, synthetic augmentation, calibrator
or externally tuned threshold is added to this model-family/tuning study.

Primary procedure: tuned__gate_selected_vote, fixed before scoring. Report an
untuned reference gate alongside it. Also report training-selected aliases
among gated procedures and among all procedures, but do not substitute a
hospital-test winner as the main selected model. A separately labelled
AUC-ranked tuned sensitivity analysis is retained. There are73 distinct
procedures and3 aliases per training context. Use exactly6 search contexts:
5 outer-training contexts plus the final430 context. Planned inner base fits:
111 specs x2 branches x5 inner folds x6 contexts =6660. Refit selected required
models after each search. Stacking uses logistic regression C=.3 on OOF base
scores, five patient-disjoint meta folds; overlapping base fits and member
selection can make inner meta scores optimistic, so the outer test evaluates
the whole procedure. Fixed probability cutoff is strictly >.5; hard-vote
ties predict0 and native classifier labels are retained for single models.

## Final external evaluation, comparison and outputs

After the internal evaluation, run the final inner search using all430
development patients. Freeze member identities, settings, ensemble definitions,
models and predictions before this run parses external labels. Fit the final
models on all430, predict all301 other-hospital records and report a SEPARATE
external-validation table. Engine code reads no external label table; hashing
that file does not parse its labels. Prior cohort inspection remains disclosed.

For every procedure on EACH cohort report accuracy, precision, recall/
sensitivity, specificity, F1, ROC-AUC, average precision, balanced accuracy,
NPV, MCC, Brier, log loss, confusion counts, n and positive count. Report
untuned-vs-tuned paired differences and family settings. Compare the registered
main gate with the new RF/XGBoost gate and the matched ordinary ensembles.
Include the historical equal RF/XGBoost gate and weighted gate on the SAME
430/301 patients as labelled historical references; their earlier AUC/stress
selection and preprocessing differ, so they are not identical search controls.
Do not claim 82.7% was a development-selected confirmatory historical winner.

Matched all-five soft/hard gates versus ordinary same-ten soft/hard votes
isolate routing on the identical fitted prediction pool. Selected-subset gates
can use different member sets, so those comparisons change more than routing.
Conditional paired bootstrap intervals on frozen external predictions do not
repeat training, correct multiplicity or undo hospital reuse. Subgroup tables
compare both full and clinical predictions on the same available/missing
diameter patients internally and externally. SHAP explains branch XGBoost
constituents/comparators; it is not a whole-gate or causal explanation.

Independently check all splits, train-only preprocessing statistics,6660 cached
fit metrics, parameter/family/voting choices, frozen predictions and saved
model inference. Package code, data, folds, settings, checkpoints, trained
models, both result tables, patient predictions, explanations and verification
in one ZIP. Report negative or mixed results without changing the protocol.
