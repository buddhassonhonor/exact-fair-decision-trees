# Exact Fair Decision Trees

Public artifact repository for the paper "Exact Fair Decision Tree Learning with Solver-Level Feasibility Certificates".

## Contents

- `experiment/`: solver implementation, experiment runners, and analysis scripts
- `experiment/outputs/`: processed result tables and run summaries used in the paper
- `figures/`: generated figures used in the manuscript and supporting analysis
- `requirements.txt`: Python dependencies for the artifact

## Environment

Recommended Python version: 3.11+

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Main Reproduction Steps

Run the primary exact-tree experiments:

```bash
python experiment/run_experiments.py
```

Run the Fairlearn baselines:

```bash
python experiment/run_fairlearn_baselines.py
```

Run the depth-3 / scaling studies:

```bash
python experiment/run_main_d3.py
python experiment/run_eo_scaling.py
```

Regenerate analysis summaries and plots:

```bash
python experiment/analyze_revision_results.py
python experiment/analyze_revision_round2.py
python experiment/analyze_cross_method.py
python experiment/analyze_scaling_round3.py
```

## Data

The experiments use public benchmark datasets. Processed outputs needed to reproduce the reported tables and figures are included in `experiment/outputs/`. No newly collected human-subject data are included in this repository.

## Notes

This repository intentionally excludes manuscript sources, PDFs, cover letters, and local writing notes. It is scoped to the reproducibility artifact only.
