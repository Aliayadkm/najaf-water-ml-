# An AI System for Early Detection of Microbial Contamination in Drinking Water in Najaf City, Iraq

Code accompanying the paper (authors: Ali Ayad Kdhm, Samah Nouri Saeed, Fatima Mutashar Khudhair Al-Kaab, Ali Salam Ali, Riyadh Ghafel Abdul Hussein Al-Khafaji).

Paper / DOI: _add after publication_

## What is here
- `water_contamination_ml.py` - full pipeline: stratified 80/20 split, train-only median imputation and scaling, Random Forest and SVM (5-fold grid search), XGBoost (Optuna, 80 trials), DNN (Keras), metrics (Accuracy, Sensitivity, Specificity, Precision, F1, AUC-ROC, MCC), McNemar test, XGBoost gain importance, and figures.
- `data/` - data description and CSV template.
- `requirements.txt` - dependencies. Python 3.11, `random_state = 42`.

## Reported results (as published)
The raw dataset was lost in a laboratory fire, so the published results cannot be regenerated from this repository.
They are provided as reported in the paper:
- `reported_results/table3_performance_reported.csv` (Table 3), `reported_results/table4_feature_importance_reported.csv` (Table 4)
- `reported_results/figures/` (Figures 1-8, original images from the manuscript)

See `DATA_AVAILABILITY.md`.

## Run the pipeline on a dataset in the same format
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python water_contamination_ml.py --csv data/water_samples.csv --out results
```
(`data/water_samples.csv` is not included; see `data/README.md`.)
Outputs: `results/table3_performance.csv`, `results/table4_feature_importance.csv`, and figures `fig1`-`fig8`.

## Synthetic mode (testing only)
Running without `--csv` generates **synthetic** data from the summary statistics in Table 2.
It exists only to check that the code runs. Its numbers are **not** results of the study and
must not be compared with or cited as the paper's results.

## Limitations
Single governorate, 500 samples, 100-sample test set; external validation is still needed (see paper).

## License
MIT
