"""The model as both the FastAPI service and the Azure ML endpoint load it."""
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from claims_risk.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logger = logging.getLogger("claims_risk.serve")


class ModelBundle:
    def __init__(self, artifact_dir: str | Path = "results/model_artifacts") -> None:
        self.artifact_dir = Path(artifact_dir)
        self.severity = None
        self.quantiles: dict[str, Any] = {}
        self.card: dict[str, list[str]] = {}
        self.loaded = False

    def load(self) -> None:
        try:
            import lightgbm as lgb
            self.severity = lgb.Booster(model_file=str(self.artifact_dir / "severity.txt"))
            for q in (50, 90, 99):
                self.quantiles[str(q)] = lgb.Booster(model_file=str(self.artifact_dir / f"quantile_{q}.txt"))
            self.card = json.loads((self.artifact_dir / "card.json").read_text())
            self.loaded = True
            logger.info("model loaded from %s", self.artifact_dir)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - defensive
            logger.warning("model not loaded (%s); scoring requests will be refused", exc)

    def _vector(self, columns: list[str], rows: list[list[Any]]) -> np.ndarray:
        idx = {c: i for i, c in enumerate(columns)}
        out = np.zeros((len(rows), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)), dtype="float64")
        for j, col in enumerate(NUMERIC_FEATURES):
            if col in idx:
                out[:, j] = [float(r[idx[col]]) for r in rows]
        offset = len(NUMERIC_FEATURES)
        for k, col in enumerate(CATEGORICAL_FEATURES):
            cats = self.card.get(col, [])
            mapping = {v: i for i, v in enumerate(cats)}
            if col in idx:
                out[:, offset + k] = [mapping.get(r[idx[col]], 0) for r in rows]
        return out

    def predict(self, columns: list[str], rows: list[list[Any]]) -> list[dict[str, float]]:
        if not self.loaded:
            raise RuntimeError("model not loaded")
        X = self._vector(columns, rows)
        sev = self.severity.predict(X)
        p50 = self.quantiles["50"].predict(X)
        p90 = self.quantiles["90"].predict(X)
        p99 = self.quantiles["99"].predict(X)
        return [
            {
                "predicted_severity": float(sev[i]),
                "p50": float(p50[i]),
                "p90": float(p90[i]),
                "p99": float(p99[i]),
            }
            for i in range(len(rows))
        ]
