#!/usr/bin/env bash
# Reproduce every result in the final paper (paper/report.pdf), in run order.
set -euo pipefail
cd "$(dirname "$0")"
python run_experiments.py            # main comparison: 5 seeds x 2 split designs
python summarize.py                  # summary table, bootstrap, Figs. 1-2
python verify_results.py             # integrity checks on the main run
python report3_analyses.py           # imbalance, recalibration, sensitivity, subgroups, importance
python report3_summarize.py          # Figs. 4-5 and robustness tables
python final_overlap_experiment.py   # controlled overlap experiment
python final_completion_analyses.py  # subgroup calibration after Platt scaling, SMOTENC at ratio 0.5
python final_summarize.py            # patient bootstraps, Tables IV-VII inputs, Fig. 3
