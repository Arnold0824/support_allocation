# Support Allocation Fairness Audit in Higher-Education Risk Prediction

This repository contains code and aggregate outputs for auditing how higher-education risk prediction can translate into support-list allocation under scarce student-support capacity.

## Data Access

Raw data are not included.

- OULAD: obtain the seven Open University Learning Analytics Dataset CSV files from https://analyse.kmi.open.ac.uk/open_dataset and place them in `OULAD/`.
- UCI dropout dataset: obtain the semicolon-delimited data file from https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success and place it at `UCI_data/data.csv`.

The public folder includes analysis code, protocols, aggregate result tables, and figures. It does not include raw OULAD data, raw UCI data, downloaded literature PDFs, row-level prediction files, or project working files.

## Main Commands

Run commands from the repository root after adding the raw data folders:

```bash
python3 scripts/run_data_audit.py --tag initial
python3 scripts/run_baselines.py --models logreg random_forest hgb --feature-sets full sensitive_removed proxy_controlled behavior_only --tag full_v2
python3 scripts/run_intervention_simulation.py --model hgb --feature-set full --tag full_v2_hgb_full
python3 scripts/run_intervention_simulation.py --model hgb --feature-set sensitive_removed --tag full_v2_hgb_sensitive_removed
python3 scripts/run_proxy_leakage.py --model hgb --tag full_v2
python3 scripts/run_topk_bootstrap.py --feature-sets full sensitive_removed behavior_only --group-columns highest_education --n-bootstrap 1000 --tag full_v2
python3 scripts/run_window_robustness.py --feature-sets full sensitive_removed behavior_only --windows 0 30 60 90 --seeds 7 13 42 --group-columns highest_education --tag full_v1
python3 scripts/run_lomo_robustness.py --feature-sets full sensitive_removed --group-columns highest_education --tag full_v1
python3 scripts/run_lomo_window_robustness.py --feature-sets full sensitive_removed --windows 0 30 60 90 --k-values 0.05 0.10 0.20 0.30 --tag full_v1
python3 scripts/run_uci_protocol_transfer.py --tag v1 --update-shared-reports
python3 scripts/run_capacity_sensitivity_audit.py --tag v1
python3 scripts/build_paper_assets.py
python3 -m unittest discover -s tests -v
```

## Folder Layout

- `src/`: reusable data, feature, model, metric, split, and plotting utilities.
- `scripts/`: analysis scripts for OULAD and UCI support-allocation audits.
- `docs/methods/`: method notes for labels, features, metrics, and data fields.
- `outputs/tables/`: cleaned aggregate result tables used for the reported evidence.
- `outputs/figures/`: generated figures.
- `tests/`: lightweight public smoke tests.
- `MANIFEST.csv`: file inventory with SHA-256 hashes.

## Scope

The code audits predictive scores as support-list allocation scenarios. It does not claim observed intervention effects, causal effects of support, or a universal allocation policy.
