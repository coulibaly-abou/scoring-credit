"""API de scoring (FastAPI).

Lancement : ``uvicorn scoring.serving.api:app`` (bundle désigné par la variable
d'environnement ``SCORING_BUNDLE``, par défaut ``artifacts/bundle``).

Endpoints :
  - ``GET  /health``      : disponibilité ;
  - ``GET  /model``       : version, cut-off, performance de test, variables ;
  - ``POST /score``       : une demande ;
  - ``POST /score/batch`` : un lot (taille bornée).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from scoring.serving.schemas import Application, BatchRequest, ModelInfo, ScoreResult
from scoring.serving.service import ScoringService

logger = logging.getLogger("scoring.api")

BUNDLE_ENV = "SCORING_BUNDLE"
MAX_BATCH_ENV = "SCORING_MAX_BATCH"


def _bundle_path() -> Path:
    return Path(os.environ.get(BUNDLE_ENV, "artifacts/bundle"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge le bundle une fois au démarrage (pas à chaque requête)."""
    app.state.service = ScoringService.load(_bundle_path())
    app.state.max_batch = int(os.environ.get(MAX_BATCH_ENV, "1000"))
    logger.info("Modèle chargé : %s", app.state.service.metadata["model_version"])
    yield


app = FastAPI(
    title="Scoring PD d'octroi",
    description="Probabilité de défaut, score, classe de risque, décision et motifs.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Ajoute la durée de traitement en en-tête (suivi de la latence)."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


def _service(request: Request) -> ScoringService:
    service: ScoringService = request.app.state.service
    return service


@app.get("/health")
def health() -> dict[str, str]:
    """Disponibilité du service."""
    return {"status": "ok"}


@app.get("/model", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    """Description du modèle servi (traçabilité)."""
    m = _service(request).metadata
    return ModelInfo(
        model_version=m["model_version"],
        model_name=m["model_name"],
        features=m["features"],
        cutoff_pd=m["cutoff_pd"],
        manual_review_relative_band=m["manual_review_relative_band"],
        n_grades=len(m["grade_edges"]) + 1,
        test_gini=m["test_gini"],
        created_at=m["created_at"],
        git_commit=m["git_commit"],
    )


@app.post("/score", response_model=ScoreResult)
def score(application: Application, request: Request) -> ScoreResult:
    """Score d'une demande."""
    [result] = _service(request).score([application.model_dump()])
    return ScoreResult(**result)


@app.post("/score/batch", response_model=list[ScoreResult])
def score_batch(batch: BatchRequest, request: Request) -> list[ScoreResult]:
    """Score d'un lot de demandes."""
    if len(batch.applications) > request.app.state.max_batch:
        raise HTTPException(413, f"Lot limité à {request.app.state.max_batch} demandes")
    results = _service(request).score([a.model_dump() for a in batch.applications])
    return [ScoreResult(**r) for r in results]
