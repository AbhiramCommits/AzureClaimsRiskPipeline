import logging
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from claims_risk.scoring import ModelBundle

logger = logging.getLogger("claims_risk.serve")
logging.basicConfig(level=logging.INFO, format='{"ts": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}')

MODEL_VERSION = "claims-severity:1"


class InputData(BaseModel):
    input_data: dict[str, Any]


bundle = ModelBundle()
app = FastAPI(title="Azure Claims Risk Scoring API", version="1.0.0")
bundle.load()


@app.on_event("startup")
def _startup() -> None:
    bundle.load()


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": "claims-severity-scoring", "model_version": MODEL_VERSION, "model_loaded": bundle.loaded}


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "healthy", "model_loaded": bundle.loaded}


@app.post("/score")
def score(payload: InputData) -> dict[str, Any]:
    if not bundle.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    start = time.perf_counter()
    try:
        data = payload.input_data
        columns = data["columns"]
        rows = data["data"]
        preds = bundle.predict(columns, rows)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid input_data: {exc}")
    latency_ms = (time.perf_counter() - start) * 1000.0
    logger.info("scored %d rows in %.3f ms", len(rows), latency_ms)
    for p in preds:
        p["model_version"] = MODEL_VERSION
    return {"predictions": preds, "latency_ms": latency_ms, "model_version": MODEL_VERSION}
