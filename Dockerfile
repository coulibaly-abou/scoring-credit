# Image de l'API de scoring. Construction : `make bundle` puis `docker build -t scoring-api .`
# Lancement : `docker run -p 8000:8000 -e SCORING_API_KEY=<clé de 16+ caractères> scoring-api`
# (la clé n'est jamais copiée dans l'image ; sans elle, l'API refuse de démarrer).
# Le bundle (artifacts/bundle) est copié dans l'image : une image = une version de modèle.
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    SCORING_BUNDLE=/app/artifacts/bundle

# libgomp : requis par LightGBM (dépendance du paquet, même si l'API sert la scorecard).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --locked --no-dev
COPY artifacts/bundle ./artifacts/bundle

# Utilisateur non privilégié.
RUN useradd --create-home --uid 1000 scoring && chown -R scoring /app
USER scoring

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "scoring.serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
