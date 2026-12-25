"""Run the Spark stages and the training on Azure ML; deploy the model, call it and delete the endpoint.

    python azureml/run.py spark --out results/azure_spark    # writes the job's results there
    python azureml/run.py train --out results/azure_ml
    python azureml/run.py serve --out results/azure_endpoint.json

Needs AZURE_SUBSCRIPTION, AZURE_RESOURCE_GROUP, AZURE_ML_WORKSPACE, AZURE_STORAGE_ACCOUNT and az login.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from azure.ai.ml import (
    MLClient,
    load_compute,
    load_job,
    load_online_deployment,
    load_online_endpoint,
)
from azure.ai.ml.entities import AzureDataLakeGen2Datastore
from azure.identity import AzureCliCredential

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))


def client() -> MLClient:
    return MLClient(AzureCliCredential(process_timeout=60), os.environ["AZURE_SUBSCRIPTION"],
                    os.environ["AZURE_RESOURCE_GROUP"], os.environ["AZURE_ML_WORKSPACE"])


def allow_using_the_lake(principal: str) -> None:
    """Let the identity of the job machines read and write the lake."""
    scope = (f"/subscriptions/{os.environ['AZURE_SUBSCRIPTION']}/resourceGroups/{os.environ['AZURE_RESOURCE_GROUP']}"
             f"/providers/Microsoft.Storage/storageAccounts/{os.environ['AZURE_STORAGE_ACCOUNT']}")
    subprocess.run(["az", "role", "assignment", "create", "--assignee-object-id", principal,
                    "--assignee-principal-type", "ServicePrincipal", "--role", "Storage Blob Data Contributor",
                    "--scope", scope, "-o", "none"], check=True)


def run_job(ml: MLClient, file: str, out: Path) -> None:
    if "train" not in [c.name for c in ml.compute.list()]:
        compute = ml.compute.begin_create_or_update(load_compute(HERE / "compute.yml")).result()
        allow_using_the_lake(compute.identity.principal_id)
        time.sleep(120)  # a new role takes a moment to work
    # No key: the jobs reach the lake with the machine's identity.
    ml.datastores.create_or_update(AzureDataLakeGen2Datastore(
        name="lake", account_name=os.environ["AZURE_STORAGE_ACCOUNT"], filesystem="datalake"))
    job = load_job(HERE / file)
    job = ml.jobs.create_or_update(job)
    print("job", job.name, flush=True)
    status = None
    while (current := ml.jobs.get(job.name)).status not in ("Completed", "Failed", "Canceled"):
        if current.status != status:
            status = current.status
            print(time.strftime("%H:%M:%S"), status, flush=True)
        time.sleep(20)
    print(time.strftime("%H:%M:%S"), current.status, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        if current.status != "Completed":
            ml.jobs.download(job.name, download_path=folder)
            log = next(Path(folder).rglob("std_log.txt"), None)
            raise SystemExit(log.read_text()[-4000:] if log else "the job failed without a log")
        ml.jobs.download(job.name, output_name="results", download_path=folder)
        shutil.copytree(Path(folder) / "named-outputs" / "results", out, dirs_exist_ok=True)


def serve(ml: MLClient, out: Path) -> None:
    from claims_risk.scoring import ModelBundle
    file = HERE / "sample_request.json"
    request = json.loads(file.read_text())["input_data"]
    local = ModelBundle(ROOT / "results" / "model_artifacts")
    local.load()

    endpoint = load_online_endpoint(HERE / "endpoint.yml")
    endpoint.name = f"claims-risk-{uuid.uuid4().hex[:8]}"  # the name must be unique in the region
    started = time.time()
    try:
        ml.online_endpoints.begin_create_or_update(endpoint).result()
        deployment = load_online_deployment(HERE / "deployment.yml")
        deployment.endpoint_name = endpoint.name
        ml.online_deployments.begin_create_or_update(deployment).result()
        endpoint.traffic = {deployment.name: 100}
        ml.online_endpoints.begin_create_or_update(endpoint).result()
        deployed = time.time() - started
        seconds = []
        for _ in range(100):
            sent = time.perf_counter()
            answer = ml.online_endpoints.invoke(endpoint.name, request_file=str(file))
            seconds.append(time.perf_counter() - sent)
        predictions = json.loads(answer)["predictions"]
        expected = local.predict(request["columns"], request["data"])
        report = {
            "instance_type": deployment.instance_type,
            "deploy_seconds": round(deployed),
            "requests": len(seconds),
            "rows_per_request": len(expected),
            "client_ms_p50": round(statistics.median(seconds) * 1000),
            "prediction": predictions[0],
            "same_as_local_model": all(
                abs(found[k] - v) <= 1e-6 * abs(v) for found, want in zip(predictions, expected, strict=True) for k, v in want.items()),
        }
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        ml.online_endpoints.begin_delete(endpoint.name).result()
        print("endpoint deleted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["spark", "train", "serve"])
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.step == "serve":
        serve(client(), arguments.out)
    else:
        run_job(client(), f"{arguments.step}.yml", arguments.out)
