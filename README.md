# AzureClaimsRiskPipeline

Predicts the size of property and equipment insurance losses from 30 million synthetic policy records.
PySpark builds the features, and a Tweedie GLM, LightGBM and a PyTorch network are compared on later policy years.
The best model by validation error is served by a small FastAPI service in Docker or by an Azure ML endpoint.

**Measured on:** an Apple M3 laptop with local Spark, and Azure in West US 3: a Data Lake Gen2 account and one 16-vCPU Azure ML machine (Standard_F16s_v2).

## Results

Synthetic losses: about one policy in five has a loss, its size is lognormal, and 2% of losses are 10 to 50 times larger. Training uses policy years 2015–2021, validation 2022 and the test 2023–2024 (6,000,232 rows).

| Model | MAE | RMSE | Gamma deviance | Pinball 0.5 | Pinball 0.9 | Pinball 0.99 | Normalized Gini |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean of the training data | 11,662 | 80,945 | 35.91 | 5,831 | 5,817 | 5,814 | 0.000 |
| Tweedie GLM | **10,294** | 80,467 | 34.90 | 5,147 | 5,575 | 5,671 | **0.124** |
| LightGBM | 10,699 | **80,388** | **34.79** | **3,534** | **4,827** | **2,985** | 0.118 |

- **The GLM beats LightGBM on MAE and on ranking risks (Gini).** The simulator multiplies its risk factors, which is what the GLM's log link assumes. LightGBM leads on RMSE by only 0.1%.
- LightGBM's pinball losses come from three separate quantile models; the other two rows use their mean prediction, so those columns are not a like-for-like comparison.
- The tenth of policies that LightGBM rates riskiest has 4.1 times the average loss. Actual losses were 1.04 times its predictions in both test years, and 1.18 times the GLM's.
- 79.7% of records have no loss. The median loss is $0, the 99th percentile $90,528 and the maximum $28.4 million.

### Laptop and Azure

The whole run, repeated on Azure with the same 30 million rows:

| Step | Laptop | Azure ML machine |
|---|---:|---:|
| Generate 30 million rows | 76.8 s | 35.0 s |
| Feature engineering in Spark | 120 s | 66 s |
| Train the LightGBM severity model on 21 million rows | 127 s | 52 s |
| Score 6,000,232 rows | 12.6 s | 7.2 s |
| LightGBM test RMSE | 80,388 | 80,389 |
| LightGBM test Gini | 0.118 | 0.118 |

Both runs have the same number of rows in every split. On Azure, building the environment and starting the machine took 15 minutes before the first job ran.

| Scoring one request | Result |
|---|---|
| Local `/score`, 300 requests, one row each | p50 1.8 ms, p99 5.2 ms |
| Azure ML endpoint, 100 requests, three rows each, called from the laptop with the Azure SDK | p50 507 ms |
| Endpoint and local model give the same predictions | yes |
| Time to deploy the endpoint | 17 minutes |

Sources: [model comparison](results/model_comparison.md), [metrics](results/metrics.json), [backtest by year](results/backtest_by_year.json), [data profile](results/data_profile.json), [Azure Spark run](results/azure_spark), [Azure training](results/azure_ml/model_comparison.md), [endpoint test](results/azure_endpoint.json).

![Predicted against actual loss by decile](results/figures/lift_chart.png)

## What has been checked

| Checked | Not checked |
|---|---|
| The pipeline on 50,000 rows, the metrics and the API, in CI | |
| All 30 million rows on Azure ML, reading and writing the data lake with the machine's identity | Spark on more than one machine |
| Spark on the laptop writing to `abfss://` directly, with 200,000 rows | The same with 30 million rows |
| The Azure ML endpoint: deployed, called and deleted | The endpoint under load |
| Terraform: created and deleted | Azure Databricks: three workspaces were created but none accepted a connection, so that option was removed |

## How to run

Needs Python 3.11 and Java 17.

```bash
make setup
N_ROWS=1000000 make generate   # 30 million rows by default
make features train evaluate
make serve                     # http://localhost:8000/docs
make test
```

On Azure (needs Terraform, `az login` and `pip install azure-ai-ml azure-identity`):

```bash
export ARM_SUBSCRIPTION_ID=... ALERT_EMAIL=...
./scripts/azure_up.sh -var machine_learning=true    # data lake, budget alert, Azure ML workspace
export AZURE_SUBSCRIPTION=$ARM_SUBSCRIPTION_ID
export AZURE_RESOURCE_GROUP=$(terraform -chdir=infra/terraform output -raw resource_group)
export AZURE_ML_WORKSPACE=$(terraform -chdir=infra/terraform output -raw ml_workspace)
export AZURE_STORAGE_ACCOUNT=$(terraform -chdir=infra/terraform output -raw storage_account)
python azureml/run.py spark --out results/azure_spark
python azureml/run.py train --out results/azure_ml
python azureml/run.py serve --out results/azure_endpoint.json    # deletes the endpoint at the end
./scripts/azure_down.sh                                          # deletes everything
```

## Limitations

- The data is synthetic, so these errors say nothing about real claims.
- Most of the error is random tail noise that no model can predict. That is why the RMSE values are so close.
- The GLM and the PyTorch network train on 3 million rows, LightGBM on all 21 million. The PyTorch model is not in the test comparison.
- Quantiles in the data profile are exact for this dataset; its Gini figure uses only the first 100,000 losses.

## What I learned

- A more complex model does not have to win. When the risk factors multiply, as the GLM assumes, the GLM is better on the measures an insurer cares about most.
- An approximate quantile can be useless in a heavy tail. With a 1% rank error, Spark's 99th percentile came out as the maximum, $28.4 million instead of $90,528.
- **Code that has never run is probably broken.** The Azure ML script sent 13 of the 18 features, the deployment file pointed at the wrong script, and the Databricks job file had a format that Databricks doesn't accept.
- **Rehearse on a small sample before renting a machine.** With 200,000 rows the GLM won, and exporting crashed because it assumed LightGBM always wins. I found that on the laptop in seconds.
- **Read the Terraform plan every time.** Azure ML adds a container registry by itself, and the next apply wanted to rebuild the whole workspace because of it. Azure refused, which was luck, not care.
- For this size, one large machine is enough. The computing took minutes; most of the time in Azure went into building the environment and waiting for machines.
