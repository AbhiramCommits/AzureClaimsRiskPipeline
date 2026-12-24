# AzureClaimsRiskPipeline

Predicts the size of property and equipment insurance losses from 30 million synthetic policy records.
PySpark builds the features, and a Tweedie GLM, LightGBM and a PyTorch network are compared on later policy years.
The best model by validation error is served by a small FastAPI service in Docker.

Environment: everything below ran on one Apple M3 laptop with local Spark. Nothing has run in Azure yet.

## Results

Synthetic losses: a Poisson claim count, a gamma severity and a heavy tail. Training uses policy years 2015–2021, validation 2022 and the test 2023–2024 (6,000,232 rows).

| Model | MAE | RMSE | Gamma deviance | Pinball 0.5 | Pinball 0.9 | Pinball 0.99 | Normalized Gini |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean of the training data | 11,662 | 80,945 | 35.91 | 5,831 | 5,817 | 5,814 | 0.000 |
| Tweedie GLM | **10,294** | 80,467 | 34.90 | 5,147 | 5,575 | 5,671 | **0.124** |
| LightGBM | 10,699 | **80,388** | **34.79** | **3,534** | **4,827** | **2,985** | 0.118 |

- **The GLM beats LightGBM on MAE and on ranking risks (Gini).** The simulator uses a log-link mean, which is what the GLM assumes. LightGBM leads on RMSE by only 0.1%.
- LightGBM's pinball losses come from three separate quantile models; the other two rows use their mean prediction, so those columns are not a like-for-like comparison.
- The tenth of policies that LightGBM rates riskiest has 4.1 times the average loss. Actual losses were 1.04 times its predictions in both test years, and 1.18 times the GLM's.
- 79.7% of records have no loss. The median loss is $0, the 99th percentile $90,528 and the maximum $28.4 million.

| Step | Measured |
|---|---|
| Generate 30 million rows | 76.8 s, 676 MB of Parquet |
| Feature engineering in Spark | 120 s |
| Batch scoring | 6,000,232 rows in 12.6 s |
| `/score`, 300 local requests, one row each | p50 1.8 ms, p99 5.2 ms |

Sources: [model comparison](results/model_comparison.md), [metrics](results/metrics.json), [backtest by year](results/backtest_by_year.json), [data profile](results/data_profile.json).

![Predicted against actual loss by decile](results/figures/lift_chart.png)

## What has been checked

| Checked | Not checked |
|---|---|
| The pipeline on 50,000 rows, the metrics and the API, in CI | Azure mode (`abfss://` paths): written, never run |
| The Azure ML entry script returns the same scores as the local service | Deploying that endpoint |
| The Terraform plan, with a mocked Azure | Creating the resources |
| | The Databricks job file |

## How to run

Needs Python 3.11 and Java 17.

```bash
make setup
N_ROWS=1000000 make generate   # 30 million rows by default
make features train evaluate
make serve                     # http://localhost:8000/docs
make test
```

`scripts/azure_up.sh` creates a data lake with a monthly budget alert, and optionally Databricks and Azure ML workspaces. `scripts/azure_down.sh` deletes them.

## Limitations

- The data is synthetic, so these errors say nothing about real claims.
- Most of the error is random tail noise that no model can predict. That is why the RMSE values are so close.
- The GLM and the PyTorch network train on 3 million rows, LightGBM on all 21 million. The PyTorch model is not in the test comparison.
- Quantiles in the data profile are exact for this dataset; its Gini figure uses only the first 100,000 losses.

## What I learned

- A more complex model does not have to win. When the data follows the GLM's assumptions, the GLM is better on the measures an insurer cares about most.
- An approximate quantile can be useless in a heavy tail. With a 1% rank error, Spark's 99th percentile came out as the maximum, $28.4 million instead of $90,528.
- Code that has never run is probably broken. The Azure ML script sent 13 of the 18 features and the deployment file pointed at the wrong script. Both services now share one scoring class, and a test compares them.
