# Patient-level vs. encounter-level validation for diabetes readmission

CSCI 550 (Advanced Data Mining), Montana State University  
Muhammad Shehzore Hashmi, Ahmad Sultan, Akshay Kumar Dosapati

The final paper is in `paper/report.pdf` (Word version: `paper/report.docx`).

## What this project is about

We predict whether a diabetes patient will be readmitted to hospital within 30 days, using the public Diabetes 130-US Hospitals dataset. Many patients in this data have more than one hospital visit. If you split the data into training and test sets by visit, the same patient can end up on both sides. We wanted to know how much that changes the results.

So we compared two ways of splitting:

- **By patient:** every patient is either in training or in testing, never both.
- **By visit:** visits are split at random, so some test patients were also seen in training.

We tested four models (L2 and L1 logistic regression, random forest and LightGBM), repeated everything with five random seeds, and then ran extra checks on class imbalance, calibration, subgroups and feature importance.

The main findings:

- LightGBM does best on new patients, but all models are modest (average precision 0.21 to 0.23, about twice chance).
- Splitting by visit makes scores look a little better and changes which model comes out on top.
- Seen patients score very differently from unseen ones. A controlled experiment shows this is mostly because of *which* patients end up seen, not because the models memorize them. Random forest is the one exception, with a small gain.

These are results on a historical dataset. The models are not meant for clinical use.

## Setup

You need Python 3.12 (3.13 also works). Create a virtual environment and install the packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate it with `.venv\Scripts\activate` instead. On a Mac, LightGBM may need `brew install libomp`.

The data downloads automatically the first time you run the main script. If the download fails, get the ZIP from https://archive.ics.uci.edu/dataset/296 and put `diabetic_data.csv` in a folder called `data/`. The dataset is by Clore, Cios, DeShazo and Strack (2014), CC BY 4.0, https://doi.org/10.24432/C5230J. We don't include the raw data in this repo.

## Running everything

Run these in order (or just run `bash build_report.sh`, which does the same thing):

```bash
python run_experiments.py           # main experiment: 4 models, 2 split types, 5 seeds
python summarize.py                 # summary tables and the first figures
python verify_results.py            # checks the main results (should print PASS)
python report3_analyses.py          # imbalance, calibration, sensitivity, subgroups, importance
python report3_summarize.py         # tables and figures for those checks
python final_overlap_experiment.py  # the controlled overlap experiment
python final_completion_analyses.py # calibration by subgroup, SMOTENC at a 0.5 ratio
python final_summarize.py           # confidence intervals, final tables and Fig. 3
```

On a normal laptop the whole thing takes roughly 30 to 60 minutes. The main experiment is the slow part. To speed it up, you can run each seed in its own terminal, for example `RUN_SEED=11 python run_experiments.py` for seeds 11, 23, 42, 67 and 101, and then run `python run_experiments.py` once more to combine them. The analysis scripts after it work the same way.

You will see some `FutureWarning` messages from scikit-learn. They are harmless.

## How the experiment works

- We drop visits that ended in death or hospice (discharge codes 11, 13, 14, 19, 20, 21), since those patients can't be readmitted. That leaves 99,343 visits from 69,990 patients, and 11.4% of them were readmitted within 30 days.
- The patient ID is only used to build the splits. It is never a model input.
- A lab value of "None" means the test wasn't done, so we keep it as its own category instead of treating it as missing.
- Each split holds out 20% for testing. Model settings are picked with 5-fold cross-validation on the training part only, and the test set is scored once at the end.
- Anything the model learns (scaling, encoding, class weights, oversampling, calibration) is fitted on training data only.
- Seeds are 11, 23, 42, 67 and 101. Confidence intervals come from 1,000 bootstrap samples of patients.

**The controlled overlap experiment** (`final_overlap_experiment.py`) was added after feedback on Progress Report 3. It keeps the test records, the model settings, and the size and make-up of the training set the same, and changes only one thing: whether the test patients' other visits are in the training data. We pair each test patient with a matched patient (same number of visits and readmissions), so the two training sets are identical in size and very similar in content. A group of single-visit patients acts as a control and should show no difference, and it doesn't. Because the data have no visit dates, the held-out visit is picked at random, and the models rank these test visits close to chance, so the experiment rules out memorization rather than every possible overlap effect.

## What's in the repo

- `paper/`: the final paper (`report.pdf`, `report.docx`), our response to the Report 3 feedback, and the contribution statement.
- `results/`: all saved results the paper uses, as CSV and JSON files. Every number in the paper comes from here.
- `figures/`: the figures in the paper.
- The Python scripts listed above, plus `requirements.txt` and `build_report.sh`.

The record-level prediction files are created on your machine when you run the code, but they are not uploaded here because they contain individual hospital records.

## Notes

- We reran the full pipeline from scratch in December 2026 and got the same results. `verify_results.py` passed, and the confidence intervals are the same every time (the bootstrap uses a fixed seed).
- A few small changes were made early on for speed, before any test results were looked at. Random forest gets a dense input matrix, and the L1 model's tuning grid was narrowed to C = 0.01 and 0.1.
- SMOTENC needs imbalanced-learn 0.14.2 with scikit-learn 1.8. Older versions of imbalanced-learn fail to import.
- Main limitations: the data is old (1999 to 2008) and has no visit dates, readmissions to other hospitals aren't recorded, and the model works less well for some groups (older patients, African American patients). See Section VIII of the paper for more.
