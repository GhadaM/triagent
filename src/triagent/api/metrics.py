"""Prometheus metrics: the golden signals for the API, plus model behaviour."""

import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from prometheus_client import Counter, Gauge, Histogram

from triagent.agent.llm import Completion

REQUESTS = Counter(
    "triagent_http_requests_total",
    "HTTP requests, by method, route and status code.",
    ["method", "path", "status"],
)
LATENCY = Histogram(
    "triagent_http_request_duration_seconds",
    "HTTP request latency in seconds, by method and route.",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
IN_PROGRESS = Gauge(
    "triagent_http_requests_in_progress",
    "HTTP requests currently being served (saturation).",
)
PREDICTIONS = Counter(
    "triagent_predictions_total",
    "Labels predicted by /classify, by label.",
    ["label"],
)
CONFIDENCE = Histogram(
    "triagent_prediction_confidence",
    "Probability of each predicted label.",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
EMPTY_PREDICTIONS = Counter(
    "triagent_predictions_empty_total",
    "Requests where no label passed its threshold.",
)
MODEL_LOADED = Gauge("triagent_model_loaded", "1 if a model is loaded, 0 otherwise.")
MODEL_INFO = Gauge(
    "triagent_model_info", "The loaded model's version (value is always 1).", ["version"]
)
LLM_LATENCY = Histogram(
    "triagent_llm_latency_seconds",
    "Time for one LLM completion",
    ["model"],
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 32),
)
LLM_TOKENS = Counter("triagent_llm_tokens_total", "LLM tokens used", ["model", "kind"])
LLM_ERRORS = Counter("triagent_llm_errors_total", "Failed LLM calls", ["model"])
LINKS_REMOVED = Counter(
    "triagent_link_guard_removed_total", "Links removed from drafts: not in the input"
)


def record_model(version: str | None) -> None:
    """Expose which model (if any) is loaded."""
    MODEL_LOADED.set(1 if version else 0)
    MODEL_INFO.clear()
    if version:
        MODEL_INFO.labels(version=version).set(1)


def record_prediction(labels_and_probabilities: list[tuple[str, float]]) -> None:
    if not labels_and_probabilities:
        EMPTY_PREDICTIONS.inc()
    for label, probability in labels_and_probabilities:
        PREDICTIONS.labels(label=label).inc()
        CONFIDENCE.observe(probability)


def _route_path(request: Request) -> str:
    """The route template (e.g. /classify), never the raw URL, to keep label values bounded."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def record_llm(model: str, completion: Completion | None, failed: bool, removed: int) -> None:
    if completion is not None:
        LLM_LATENCY.labels(model).observe(completion.seconds)
        LLM_TOKENS.labels(model, "prompt").inc(completion.prompt_tokens)
        LLM_TOKENS.labels(model, "completion").inc(completion.completion_tokens)
    if failed:
        LLM_ERRORS.labels(model).inc()
    LINKS_REMOVED.inc(removed)


async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count every request and time it. Unhandled exceptions count as 500s."""
    if request.url.path == "/metrics":
        return await call_next(request)
    start = time.perf_counter()
    IN_PROGRESS.inc()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        IN_PROGRESS.dec()
        path = _route_path(request)
        REQUESTS.labels(request.method, path, str(status)).inc()
        LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
