"""Entry script of the Azure ML managed online endpoint."""
import json
import os
from pathlib import Path

from claims_risk.scoring import ModelBundle

_bundle: ModelBundle | None = None


def init() -> None:
    """Load the registered model; raise if it is not there, so the deployment fails."""
    global _bundle
    root = Path(os.environ["AZUREML_MODEL_DIR"])
    bundle = ModelBundle(next(root.rglob("card.json")).parent)
    bundle.load()
    if not bundle.loaded:
        raise RuntimeError(f"no usable model in {root}")
    _bundle = bundle


def run(raw_data: str) -> dict:
    assert _bundle is not None, "init() must run first"
    data = json.loads(raw_data)["input_data"]
    return {"predictions": _bundle.predict(data["columns"], data["data"])}
