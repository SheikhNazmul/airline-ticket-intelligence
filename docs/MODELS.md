# Models

| Task | Estimator | Split | Headline metric |
|---|---|---|---|
| Demand | HistGradientBoostingRegressor | time-based 80/20 | MAE 6.79 passengers |
| Pricing | HistGradientBoostingRegressor + rules | time-based 80/20 | MAE BDT 855 |
| No-show | HistGradientBoostingClassifier | stratified 80/20 | ROC-AUC 0.693 |
| Delay (>30 min) | HistGradientBoostingClassifier | stratified 80/20 | ROC-AUC 0.699 |

Features are listed in `train.py`. Categorical features are one-hot
encoded (`handle_unknown="ignore"`); artifacts are joblib pipelines in
`models/` (git-ignored, reproduced by `python train.py`).

Data is synthetic/model data — see the honesty note in the README.
