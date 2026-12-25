# Model Comparison (2023-2024 policy-year holdout)

| Model | MAE | RMSE | Gamma Deviance | Pinball 0.5 | Pinball 0.9 | Pinball 0.99 | Norm. Gini | Calib slope | Calib intercept |
|---|---|---|---|---|---|---|---|---|---|
| global_mean | 11,661.7 | 80,945.3 | 35.9062 | 5,830.8 | 5,816.7 | 5,813.5 | 0.0000 | 0.4975 | 3,534.3 |
| tweedie_glm | 10,321.2 | 80,463.6 | 34.8976 | 5,160.6 | 5,568.5 | 5,660.2 | 0.1235 | 1.3067 | -835.9 |
| lightgbm | 10,699.3 | 80,388.7 | 34.7883 | 3,534.3 | 4,827.3 | 2,986.3 | 0.1177 | 1.0770 | -243.9 |

## LightGBM improvement over baselines (holdout)

| Metric | vs global mean | vs Tweedie GLM |
|---|---|---|
| MAE | 8.25% | -3.66% |
| RMSE | 0.69% | 0.09% |
| Gamma deviance | 3.11% | 0.31% |

Top-decile lift (LightGBM, holdout): **4.0605**
