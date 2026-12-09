# Patient-level versus encounter-level validation for diabetes readmission

CSCI 550, Montana State University. Authors: Muhammad Shehzore Hashmi, Ahmad Sultan, Akshay Kumar Dosapati.

This repository accompanies Progress Reports 2 and 3. It compares L2/L1 logistic regression, random forest and LightGBM across five seeds and two validation protocols. An unweighted logistic reference and constant-score baseline are included. Findings are historical benchmark results, not clinical validation.

## Reproduce

Use Python 3.12 and install `requirements.txt` in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_experiments.py
python summarize.py
python verify_results.py
python generate_report_results.py
# Report 3 analyses (patient-level design, weighted L2 and LightGBM)
python report3_analyses.py
python report3_summarize.py
# Final report analyses
python final_overlap_experiment.py      # controlled overlap experiment (needs only the data)
python final_completion_analyses.py     # subgroup calibration after Platt scaling, SMOTENC at ratio 0.5
python final_summarize.py               # patient bootstraps, final tables and Fig. final_overlap
# Report 2 LaTeX manuscript (the final paper is paper/final/CSCI550_Final_Report.docx and .pdf)
cd paper
pdflatex -interaction=nonstopmode -halt-on-error report.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

The runner downloads the original UCI ZIP if `data/diabetic_data.csv` is absent. Data source: https://doi.org/10.24432/C5230J, CC BY 4.0. Cite Clore, Cios, DeShazo and Strack (2014). Raw data are not redistributed; retain the dataset's attribution and license when sharing derivatives. `results/audit.json` records the checksum.

The main run contains 500 candidate fits (10 partitions x 5 folds x 5 model variants x 2 candidates), 50 selected final fits, and 10 constant predictions. Runtime depends on CPU and numerical libraries. Two model threads are used. Five independent seeds can be run concurrently using `RUN_SEED`, then aggregate by running the ordinary command, which resumes completed partitions. Do not modify the protocol while reusing outputs: use a fresh results directory for a changed experiment.

## Protocol

- Exclude discharge codes 11, 13, 14, 19, 20, 21. Retain other encounters, including repeated patients and transfers.
- Target `<30` versus `>30`/`NO`; prediction point is discharge.
- Drop identifiers and weight. Preserve literal `None` laboratory values as not performed; preserve `?` separately as unknown.
- Eight numerical columns are standardized; other columns are one-hot encoded. Diagnoses use fixed clinical category rules.
- GroupShuffleSplit holds out 20% of patients. StratifiedShuffleSplit holds out 20% of encounters in the diagnostic arm.
- Seeds: 11, 23, 42, 67, 101. Five-fold StratifiedGroupKFold or StratifiedKFold inside the respective development partition.
- All preprocessing, class weights and embedded L1 selection fit on training folds only. The main run uses no resampling; SMOTENC is a separate Report 3 comparison.
- Select candidate by mean validation AP; choose F1 threshold using selected candidate's out-of-fold development predictions.
- Refit on development data, evaluate held-out data once. Record model-dependent selected settings and actual partition composition.
- AP is sklearn average precision, not trapezoidal PR area.
- Bootstrap: 1,000 patient-cluster replicates on prespecified patient holdout seed 42, identical clusters for all model comparisons. Intervals are conditional and exploratory; no multiple-comparison adjustment.

## Report 3 analyses

`report3_analyses.py` reuses the patient-level partitions, seeds and hyperparameters selected in the main run, so each analysis changes one factor. It needs the local prediction files written by `run_experiments.py`. Models: weighted L2 logistic regression (main baseline) and LightGBM.

- Imbalance handling: class weights (main), no weighting, and SMOTENC (numeric columns standardized on development data, minority oversampled to 1:1, k=5, then encoded and fitted without weights).
- Recalibration: Platt scaling and isotonic regression fitted on out-of-fold development predictions from the same five grouped folds, then applied to the test predictions. Calibration slope is the coefficient of a logistic regression of the outcome on the logit of the prediction.
- Sensitivity: home discharges only (codes 1, 6, 8, both development and test restricted on the same partition); refit without `discharge_disposition_id`; main predictions re-scored with equal weight per test patient (all four models).
- Subgroups: age band (<50, 50-69, 70+), gender, race (Hispanic, Asian, other and unknown pooled).
- Permutation importance: each raw variable shuffled in the test set, three repeats per seed, drop in AP. A refit check asserts the refitted model reproduces the main-run predictions.
- Seen/unseen breakdown: encounter-level test sets split into seen and unseen patients, and unseen further into repeat and single-encounter patients; patient-level test sets split into repeat and single-encounter patients.

Runtime is about 3 to 7 minutes per seed on two cores. Seeds can run in parallel with `RUN_SEED=<n>`; `report3_summarize.py` merges the per-seed files. Only aggregate metrics and binned calibration curves are written; no record-level predictions are published.

Reproducibility check (Nov. 2026): a fresh rerun of `run_experiments.py` reproduced all 60 Report 2 test results, selected settings and splits (largest absolute difference 1e-16), and `report3_analyses.py` reproduces every value in Tables IV to VI of Report 3. SMOTENC needs imbalanced-learn 0.14.2 with scikit-learn 1.8 (0.14.0 fails to import).

## Final report analyses

`final_overlap_experiment.py` answers the question the Report 3 feedback raised: does it change a model's scores if other encounters of the *same test patients* are in the training data, with the test records, settings, training size and training composition held fixed? Per seed:

1. Repeat patients (two or more eligible encounters) are shuffled and split in half. One encounter of each patient in the first half is held out as its test record; the rest are its *companions*. One encounter of each patient in the second half is discarded; the rest are *kept*.
2. Patients from the two halves are matched exactly on (number of encounters, number of readmitted companion or kept encounters). Unmatched repeat patients join the shared base training data.
3. 20% of single-encounter patients are held out as a negative-control test set; the rest join the base.
4. SEEN training = base + target companions; UNSEEN training = base + kept encounters of the matched substitutes. Both have the same number of encounters, patients and positives (asserted in code); `results/final_table_overlap_balance.csv` compares their composition.
5. L2 logistic regression (C=1), random forest (min leaf 5) and LightGBM (31 leaves), the settings selected most often in the main run, are fitted on each training set with the main-run preprocessing and scored on the same test records.

`final_summarize.py` computes paired seen-minus-unseen differences on identical test records, with percentile 95% intervals from 1,000 bootstrap replicates (one test record per target patient, re-sampled within each seed and averaged over seeds). It also adds patient-cluster bootstrap intervals (1,000 replicates, five-seed means) to the seen/unseen breakdown (Table IV) and the subgroups (Table VI).

`final_completion_analyses.py` reports calibration by age, gender and race after Platt scaling (observed/expected ratio, calibration slope, Brier score) and SMOTENC with sampling ratio 0.5, on the patient-level design with the main-run partitions and settings. It needs the local prediction files from `run_experiments.py`.

Both analysis scripts accept `RUN_SEED=<n>` for parallel runs; `final_summarize.py` merges the per-seed files. Record-level predictions are written only to git-ignored local files.

## Outputs

- `results/audit.json`, `missingness.csv`, `encounters_per_patient.csv`: completed audit.
- `results/metrics.csv`, `summary.csv`, `splits.csv`: per-run and aggregate evaluation.
- `results/tuning_*.json`: actual candidate fold scores.
- `results/predictions_*.csv.gz`, `partition_*.csv.gz`: generated locally; intentionally excluded from publication because they contain encounter-level records.
- `results/bootstrap.csv`, `seen_unseen.csv`: conditional uncertainty and descriptive overlap diagnostics.
- `results/report3_*.csv`: per-seed Report 3 results; `report3_table_*.csv` are the five-seed means and SDs used in the Report 3 tables; `report3_split_gap_by_seed.csv` gives the encounter-minus-patient AP gap for each seed (RQ2).
- `figures/report3_calibration.*`, `figures/report3_importance.*`: final paper Figs. 4 and 5 (Report 3 Figs. 3 and 4).
- `results/final_overlap_metrics.csv`, `final_overlap_balance.csv`: per-seed controlled-experiment scores and training/test set composition; `final_table_overlap.csv` (paired differences with bootstrap intervals, final Table V and Fig. 3) and `final_table_overlap_balance.csv` (five-seed means).
- `results/final_table_seen_unseen_ci.csv`, `final_table_subgroups_ci.csv`: patient-bootstrap intervals for final Tables IV and VII.
- `results/final_subgroup_calibration.csv`, `final_table_subgroup_calibration.csv`: calibration by subgroup after Platt scaling (final Table VII); `final_smotenc_half.csv`, `final_table_smotenc_half.csv`: SMOTENC at ratio 0.5 (final Table VI).
- `figures/final_overlap.*`: final Fig. 3.
- `figures/`: manuscript graphics, generated by `summarize.py`.
- `paper/`: IEEEtran manuscript source, bibliography, and compiled PDF (Report 2); `paper/report3/`: Progress Report 3 manuscript; `paper/final/`: final paper (`CSCI550_Final_Report.docx` and `.pdf`), response-to-feedback memo, and contribution statement.
- `GROUP_WALKTHROUGH.md`: plain-language explanation and review questions.

## Status and limitations

Completed: audit, repeated main comparison, unweighted reference, overlap diagnostics, bootstrap, calibration diagnostic (Report 2); seen/unseen and repeat/single breakdown, SMOTENC, Platt and isotonic recalibration, home-discharge, no-disposition and patient-weighted sensitivity, demographic subgroups, permutation importance (Report 3); controlled overlap experiment, patient-bootstrap intervals for the seen/unseen and subgroup results, subgroup calibration after Platt scaling, SMOTENC at a 0.5 ratio (final paper). SHAP was replaced by permutation importance so every model is treated the same way. No causal, fairness, prospective-deployment, or external-validation claims are supported. The seen/unseen breakdown is descriptive; the controlled experiment isolates overlap on fixed test records, but draws the held-out encounter at random (the data have no dates), trains on about 25% less data than the main run, and keeps settings fixed.

Reproducibility check (Dec. 2026): the dataset was re-obtained (SHA-256 matches `results/audit.json`), `run_experiments.py` was rerun from scratch, and `verify_results.py` passed against the committed metrics; the final-report scripts were then run as listed above. `final_summarize.py` is deterministic (bootstrap seed 2026).

The initial sparse random-forest timing pilot was interrupted before producing final test results. Forest inputs were converted to dense float32 for faster fitting, with the same forest settings and study design. The L1 search was narrowed from C={0.1,1} to C={0.01,0.1} for runtime before final test scoring; L2 retains C={0.1,1}. The final run is identified by the per-seed logs; pilot `run.log` is retained only locally for provenance.

