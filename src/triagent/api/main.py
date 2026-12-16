"""FastAPI application entry point."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from triagent import __version__
from triagent.api.deps import get_model
from triagent.api.duplicates import router as duplicates_router
from triagent.api.metrics import metrics_middleware, record_model, record_prediction
from triagent.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    LabelPrediction,
)
from triagent.api.search_docs import router as search_docs_router
from triagent.api.triage import router as triage_router
from triagent.config import Settings, get_settings
from triagent.models.baseline import BaselineModel
from triagent.models.labels import clean_text

logger = logging.getLogger(__name__)


def load_model(path: Path) -> BaselineModel | None:
    """Load the model once at startup. A missing model is not fatal: /health stays up."""
    if not path.exists():
        logger.warning("No model at %s: /classify will return 503", path)
        return None
    model = BaselineModel.load(path)
    logger.info("Loaded model %s from %s", model.version, path)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Respect dependency overrides, so tests can point the app at a test model.
    settings = app.dependency_overrides.get(get_settings, get_settings)()
    app.state.model = load_model(settings.model_path)
    record_model(app.state.model.version if app.state.model else None)
    yield


app = FastAPI(
    title="Triagent",
    version=__version__,
    description="LLM-powered GitHub issue triage.",
    lifespan=lifespan,
)
app.middleware("http")(metrics_middleware)
app.include_router(duplicates_router)
app.include_router(triage_router)
app.include_router(search_docs_router)

# def get_model(request: Request) -> BaselineModel:
#     """The loaded model, or 503 Service Unavailable if there is none."""
#     model: BaselineModel | None = request.app.state.model
#     if model is None:
#         raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded")
#     return model


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Liveness probe used by Docker, CI and monitoring."""
    return HealthResponse(status="ok", version=__version__, env=settings.env)


@app.post("/classify", response_model=ClassifyResponse, tags=["triage"])
def classify(
    issue: ClassifyRequest, model: Annotated[BaselineModel, Depends(get_model)]
) -> ClassifyResponse:
    """Predict kind/* and sig/* labels for one issue."""
    scores = model.classify(clean_text(issue.title, issue.body))
    record_prediction([(s.label, s.probability) for s in scores])
    return ClassifyResponse(
        labels=[LabelPrediction(label=s.label, probability=s.probability) for s in scores],
        model_version=model.version,
    )


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
