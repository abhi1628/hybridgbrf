# Benchmark results

Produced by `python benchmarks/benchmark.py` (5-fold cross-validation, every model sees the same folds,
`random_state=0` everywhere, all other settings at their defaults unless the row says otherwise).
Numbers are mean (std) over the 5 test folds. Lower RMSE and log loss are better.

Run on 2026-12-16 with Python 3.13, scikit-learn 1.10.0, numpy 2.5, 4 CPU cores.
Fit times are per fold and only comparable within one table.
California housing was built from the 1990 census `housing.csv` (rows with a missing
`total_bedrooms` dropped, 20,433 rows) because the scikit-learn download host was not reachable;
the eight features are computed the same way scikit-learn computes them.

Row guide:

- **GBRF default**: `GRFRegressor()` / `GRFClassifier()`, 100 rounds of 10 trees, depth 3.
- **GBRF (early stop, <=1000 rounds)**: the same with `n_iterations=1000`; early stopping (on by default) picks the round count.
- **GBRF ablation (1 tree/round)**: `n_estimators_per_iteration=1, bootstrap=False, max_features=None`,
  which turns GBRF into plain stochastic gradient boosting. Comparing it with the default row shows what
  the forest inside each round adds.

## Regression
### diabetes  (n=442, features=10)

| Model | RMSE | R^2 | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 58.2494 (3.6459) | 0.4187 (0.0976) | 0.14 |
| GradientBoosting (100 rounds) | 57.8626 (3.7444) | 0.4210 (0.1280) | 0.07 |
| GradientBoosting (early stop, <=1000) | 57.7510 (3.7421) | 0.4257 (0.1161) | 0.03 |
| HistGradientBoosting | 59.0165 (4.9176) | 0.3981 (0.1408) | 0.04 |
| GBRF default (100 x 10 trees) | 56.6203 (2.5898) | 0.4508 (0.0859) | 0.41 |
| GBRF (early stop, <=1000 rounds) | 56.6203 (2.5898) | 0.4508 (0.0859) | 0.43 |
| GBRF ablation (1 tree/round) | 59.0132 (4.6580) | 0.4009 (0.1156) | 0.08 |

### friedman1  (n=2000, features=10)

| Model | RMSE | R^2 | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 1.8037 (0.0570) | 0.8701 (0.0114) | 0.21 |
| GradientBoosting (100 rounds) | 1.4165 (0.0680) | 0.9196 (0.0100) | 0.36 |
| GradientBoosting (early stop, <=1000) | 1.3368 (0.0502) | 0.9286 (0.0073) | 0.55 |
| HistGradientBoosting | 1.3364 (0.0340) | 0.9287 (0.0051) | 0.15 |
| GBRF default (100 x 10 trees) | 1.4857 (0.0256) | 0.9120 (0.0054) | 1.38 |
| GBRF (early stop, <=1000 rounds) | 1.2995 (0.0437) | 0.9325 (0.0064) | 4.63 |
| GBRF ablation (1 tree/round) | 1.3844 (0.0458) | 0.9234 (0.0075) | 0.40 |

### california  (n=20433, features=8)

| Model | RMSE | R^2 | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 0.5046 (0.0060) | 0.8089 (0.0055) | 3.24 |
| GradientBoosting (100 rounds) | 0.5324 (0.0085) | 0.7871 (0.0081) | 2.85 |
| GradientBoosting (early stop, <=1000) | 0.4923 (0.0053) | 0.8180 (0.0055) | 9.83 |
| HistGradientBoosting | 0.4679 (0.0058) | 0.8357 (0.0050) | 0.38 |
| GBRF default (100 x 10 trees) | 0.5530 (0.0087) | 0.7704 (0.0084) | 5.88 |
| GBRF (early stop, <=1000 rounds) | 0.4854 (0.0097) | 0.8230 (0.0080) | 41.39 |
| GBRF ablation (1 tree/round) | 0.5346 (0.0085) | 0.7854 (0.0080) | 2.33 |

## Classification

### breast_cancer  (n=569, features=30)

| Model | Accuracy | Log loss | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 0.9649 (0.0146) | 0.1162 (0.0323) | 0.21 |
| GradientBoosting (100 rounds) | 0.9649 (0.0184) | 0.1096 (0.0638) | 0.26 |
| GradientBoosting (early stop, <=1000) | 0.9719 (0.0116) | 0.1045 (0.0491) | 0.32 |
| HistGradientBoosting | 0.9701 (0.0119) | 0.1047 (0.0604) | 0.16 |
| GBRF default (100 x 10 trees) | 0.9631 (0.0128) | 0.0900 (0.0427) | 1.16 |
| GBRF (early stop, <=1000 rounds) | 0.9649 (0.0124) | 0.0893 (0.0448) | 1.58 |
| GBRF ablation (1 tree/round) | 0.9561 (0.0192) | 0.1179 (0.0555) | 0.22 |

### wine  (n=178, features=13)

| Model | Accuracy | Log loss | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 0.9719 (0.0176) | 0.1401 (0.0182) | 0.20 |
| GradientBoosting (100 rounds) | 0.9494 (0.0210) | 0.2469 (0.1500) | 0.18 |
| GradientBoosting (early stop, <=1000) | 0.9440 (0.0392) | 0.2068 (0.1793) | 0.08 |
| HistGradientBoosting | 0.9717 (0.0181) | 0.0647 (0.0443) | 0.07 |
| GBRF default (100 x 10 trees) | 0.9832 (0.0137) | 0.0638 (0.0380) | 1.22 |
| GBRF (early stop, <=1000 rounds) | 0.9832 (0.0137) | 0.0816 (0.0750) | 2.65 |
| GBRF ablation (1 tree/round) | 0.9552 (0.0375) | 0.1567 (0.1239) | 0.20 |

### digits  (n=1797, features=64)

| Model | Accuracy | Log loss | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 0.9733 (0.0067) | 0.3071 (0.0102) | 0.27 |
| GradientBoosting (100 rounds) | 0.9666 (0.0035) | 0.1151 (0.0191) | 5.57 |
| GradientBoosting (early stop, <=1000) | 0.9622 (0.0065) | 0.1261 (0.0233) | 5.14 |
| HistGradientBoosting | 0.9733 (0.0058) | 0.0962 (0.0273) | 1.91 |
| GBRF default (100 x 10 trees) | 0.9699 (0.0062) | 0.1559 (0.0143) | 2.40 |
| GBRF (early stop, <=1000 rounds) | 0.9783 (0.0057) | 0.0737 (0.0175) | 8.08 |
| GBRF ablation (1 tree/round) | 0.9644 (0.0114) | 0.1384 (0.0171) | 0.91 |

### synthetic_clf  (n=3000, features=20)

| Model | Accuracy | Log loss | fit time (s) |
|---|---|---|---|
| RandomForest (100 full trees) | 0.8347 (0.0155) | 0.5299 (0.0169) | 0.29 |
| GradientBoosting (100 rounds) | 0.8093 (0.0170) | 0.4972 (0.0156) | 3.02 |
| GradientBoosting (early stop, <=1000) | 0.8187 (0.0144) | 0.4738 (0.0178) | 5.03 |
| HistGradientBoosting | 0.8527 (0.0097) | 0.4706 (0.0242) | 0.61 |
| GBRF default (100 x 10 trees) | 0.7957 (0.0150) | 0.5562 (0.0175) | 2.53 |
| GBRF (early stop, <=1000 rounds) | 0.8260 (0.0159) | 0.4682 (0.0115) | 14.48 |
| GBRF ablation (1 tree/round) | 0.8133 (0.0162) | 0.4990 (0.0183) | 1.19 |

## Old (1.0.0) versus new (1.1.0) code

Same 5 folds, default settings, `random_state=0`. 1.0.0 is the code from the PyPI wheel (`n_jobs=None` so both run single-threaded).

| Dataset | Version | Result |
|---|---|---|
| diabetes | 1.0.0 | R^2 0.4307 |
| diabetes | 1.1.0 | R^2 0.4508 |
| friedman1 | 1.0.0 | R^2 0.8954 |
| friedman1 | 1.1.0 | R^2 0.9120 |
| breast_cancer (labels 0/1) | 1.0.0 | acc 0.9578, log loss 0.1921 |
| breast_cancer (labels 0/1) | 1.1.0 | acc 0.9631, log loss 0.0900 |
| breast_cancer (labels 1/2) | 1.0.0 | acc 0.6274, log loss 0.5934 |
| breast_cancer (labels 1/2) | 1.1.0 | acc 0.9631, log loss 0.0900 |
| wine (3 classes) | 1.0.0 | crashes: ValueError: could not broadcast input array from shape (3,) into shape (127,) |
| wine (3 classes) | 1.1.0 | acc 0.9832, log loss 0.0638 |
