"""API de scoring (FastAPI).

Lancement : ``uvicorn scoring.serving.api:app`` (bundle désigné par la variable
d'environnement ``SCORING_BUNDLE``, par défaut ``artifacts/bundle``).

Endpoints :
  - ``GET  /health``      : disponibilité ;
  - ``GET  /model``       : version, cut-off, performance de test, variables ;
  - ``POST /score``       : une demande ;
  - ``POST /score/batch`` : un lot (taille bornée).

Sécurité : tous les endpoints sauf ``/health`` exigent l'en-tête ``X-API-Key``
(clé lue dans ``SCORING_API_KEY``, 16 caractères minimum ; sans elle, l'API refuse de
démarrer) et chaque client est limité en nombre de requêtes par minute.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from scoring.serving.schemas import Application, BatchRequest, ModelInfo, ScoreResult
from scoring.serving.service import ScoringService

logger = logging.getLogger("scoring.api")

BUNDLE_ENV = "SCORING_BUNDLE"
MAX_BATCH_ENV = "SCORING_MAX_BATCH"
API_KEY_ENV = "SCORING_API_KEY"
RATE_LIMIT_ENV = "SCORING_RATE_LIMIT_PER_MIN"
MIN_API_KEY_LENGTH = 16
DEFAULT_RATE_LIMIT_PER_MIN = 120
RATE_WINDOW_S = 60.0


class RateLimiter:
    """Fenêtre glissante par client (en mémoire, propre à chaque worker)."""

    def __init__(
        self, max_requests: int, window_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """``max_requests`` autorisées par client sur ``window_s`` secondes."""
        self._max = max_requests
        self._window = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        """Enregistre la requête et indique si elle reste sous la limite."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) >= self._max:
                return False
            hits.append(now)
            return True


def _api_key() -> str:
    key = os.environ.get(API_KEY_ENV, "")
    if len(key) < MIN_API_KEY_LENGTH:
        raise RuntimeError(
            f"{API_KEY_ENV} absente ou trop courte ({MIN_API_KEY_LENGTH} caractères minimum) : "
            "l'API refuse de démarrer sans protection."
        )
    return key


def _bundle_path() -> Path:
    return Path(os.environ.get(BUNDLE_ENV, "artifacts/bundle"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge la clé et le bundle une fois au démarrage (pas à chaque requête)."""
    app.state.api_key = _api_key()
    app.state.limiter = RateLimiter(
        int(os.environ.get(RATE_LIMIT_ENV, str(DEFAULT_RATE_LIMIT_PER_MIN))), RATE_WINDOW_S
    )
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


def require_api_key(request: Request, x_api_key: str = Header(default="")) -> None:
    """Clé comparée en temps constant, puis limite de débit par adresse cliente."""
    expected: str = request.app.state.api_key
    if not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Clé API manquante ou invalide")
    client = request.client.host if request.client else "inconnu"
    if not request.app.state.limiter.allow(client):
        raise HTTPException(429, "Trop de requêtes : réessayez dans une minute")


SECURED = [Depends(require_api_key)]


def _service(request: Request) -> ScoringService:
    service: ScoringService = request.app.state.service
    return service


@app.get("/health")
def health() -> dict[str, str]:
    """Disponibilité du service."""
    return {"status": "ok"}


@app.get("/model", response_model=ModelInfo, dependencies=SECURED)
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


@app.post("/score", response_model=ScoreResult, dependencies=SECURED)
def score(application: Application, request: Request) -> ScoreResult:
    """Score d'une demande."""
    [result] = _service(request).score([application.model_dump()])
    return ScoreResult(**result)


@app.post("/score/batch", response_model=list[ScoreResult], dependencies=SECURED)
def score_batch(batch: BatchRequest, request: Request) -> list[ScoreResult]:
    """Score d'un lot de demandes."""
    if len(batch.applications) > request.app.state.max_batch:
        raise HTTPException(413, f"Lot limité à {request.app.state.max_batch} demandes")
    results = _service(request).score([a.model_dump() for a in batch.applications])
    return [ScoreResult(**r) for r in results]
