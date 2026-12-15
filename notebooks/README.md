# Paper pipeline (reference)

`micgms_paper_pipeline.ipynb` is the notebook used for the paper, run on Google Colab:
preprocessing (canonical 10-min grid, Tukey fences on 7-day residuals, gap limits), MIP with Optuna tuning and
day-grouped cross-validation, TSMP (LSTM, GRU, TSMixer, L-TransNet, ablations), fault injection, statistical tests,
SHAP, export for deployment, and the figures and supplementary tables.

To run it outside Colab, skip the `drive.mount` cell and set `Project_path` to this repository, with the Kaggle CSV in
`data/`. The `micgms/` package is a lighter, installable version of the same methods for deployment and the demo.
