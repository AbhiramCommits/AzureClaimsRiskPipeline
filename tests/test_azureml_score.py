import json

import pytest

import azureml_score
from claims_risk.scoring import ModelBundle

ROW = {"columns": ["log_tiv", "state", "peril"], "data": [[12.5, "CA", "Fire"]]}


def test_endpoint_gives_the_same_scores_as_the_service(monkeypatch):
    monkeypatch.setenv("AZUREML_MODEL_DIR", "results")
    azureml_score.init()
    local = ModelBundle()
    local.load()
    result = azureml_score.run(json.dumps({"input_data": ROW}))
    assert result["predictions"] == local.predict(ROW["columns"], ROW["data"])


def test_missing_model_is_an_error(tmp_path):
    bundle = ModelBundle(tmp_path)
    bundle.load()
    with pytest.raises(RuntimeError):
        bundle.predict(ROW["columns"], ROW["data"])
