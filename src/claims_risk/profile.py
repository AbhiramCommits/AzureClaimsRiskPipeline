import json
import time
from pathlib import Path

from pyspark.sql import functions as F

from claims_risk.config import Settings
from claims_risk.storage import get_lake_client, get_spark


def main():
    settings = Settings()
    lake_client = get_lake_client(settings)
    target_relpath = "claims/raw/claims"

    print("Starting data profiling...")
    start_time = time.time()

    spark, own_spark = get_spark("AzureClaimsRisk-Profile", {})

    df = lake_client.read_parquet(target_relpath)

    total_rows = df.count()
    
    files = lake_client.files(target_relpath)
    parquet_files = [name for name, _ in files if name.endswith(".parquet")]
    total_bytes = sum(size for _, size in files)
    partition_count = len({part for name in parquet_files for part in name.split("/") if part.startswith("policy_year=")})

    # Null rates per column
    null_counts = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0].asDict()
    null_rates = {k: v / total_rows for k, v in null_counts.items()}

    # Loss amount statistics (mean, median, p90, p99, max, zero-loss share)
    loss_stats = df.approxQuantile("loss_amount", [0.5, 0.9, 0.99], 0.0001)
    loss_summary = df.select(
        F.mean("loss_amount").alias("mean"),
        F.sum(F.when(F.col("loss_amount") == 0, 1).otherwise(0)).alias("zero_count")
    ).collect()[0]

    mean_loss = float(loss_summary["mean"])
    median_loss = float(loss_stats[0])
    p90_loss = float(loss_stats[1])
    p99_loss = float(loss_stats[2])
    max_loss = float(df.agg(F.max("loss_amount")).collect()[0][0])
    zero_loss_share = float(loss_summary["zero_count"]) / total_rows

    # Gini coefficient of loss concentration
    # We compute Gini on non-zero losses or overall loss_amount
    losses = [row["loss_amount"] for row in df.select("loss_amount").filter(F.col("loss_amount") > 0).limit(100000).collect()]
    gini = compute_gini(losses)

    wall_clock = time.time() - start_time

    gen_path = Path("results") / "generation.json"
    generation_wall_clock = None
    if gen_path.exists():
        with open(gen_path, "r") as f:
            generation_wall_clock = json.load(f).get("generation_wall_clock_seconds")

    profile_data = {
        "row_count": total_rows,
        "bytes_on_disk": total_bytes,
        "partition_count": partition_count,
        "file_count": len(parquet_files),
        "null_rates": null_rates,
        "loss_amount_stats": {
            "mean": mean_loss,
            "median": median_loss,
            "p90": p90_loss,
            "p99": p99_loss,
            "max": max_loss,
            "zero_loss_share": zero_loss_share,
            "gini_concentration": gini
        },
        "generation_wall_clock_seconds": generation_wall_clock,
        "profiling_wall_clock_seconds": wall_clock
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "data_profile.json", "w") as f:
        json.dump(profile_data, f, indent=4)

    print("Data profile successfully written to results/data_profile.json")
    if own_spark:
        spark.stop()

def compute_gini(x):
    import numpy as np
    x = np.array(x)
    if len(x) == 0 or np.amin(x) < 0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * x)) / (n * np.sum(x)))

if __name__ == "__main__":
    main()
