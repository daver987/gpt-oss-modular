from __future__ import annotations

import threading
import time
from typing import Optional

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

REGISTRY_LOCK = threading.Lock()
_REGISTRY = CollectorRegistry()


def _build_metrics() -> None:
    global REQUEST_COUNTER
    global REQUEST_LATENCY
    global TOKEN_COUNTER
    global BACKEND_ERROR_COUNTER

    REQUEST_COUNTER = Counter(
        "gptoss_responses_requests_total",
        "Number of /v1/responses calls handled by the shim",
        labelnames=("backend", "status"),
        registry=_REGISTRY,
    )
    REQUEST_LATENCY = Histogram(
        "gptoss_responses_latency_seconds",
        "End-to-end latency for /v1/responses calls",
        labelnames=("backend",),
        registry=_REGISTRY,
        buckets=(
            0.05,
            0.1,
            0.25,
            0.5,
            1.0,
            2.5,
            5.0,
            10.0,
            30.0,
        ),
    )
    TOKEN_COUNTER = Counter(
        "gptoss_responses_tokens_total",
        "Input/output tokens observed by the shim",
        labelnames=("backend", "direction"),
        registry=_REGISTRY,
    )
    BACKEND_ERROR_COUNTER = Counter(
        "gptoss_responses_backend_errors_total",
        "Errors observed while talking to the configured backend",
        labelnames=("backend", "phase"),
        registry=_REGISTRY,
    )


def _ensure_metrics() -> None:
    if "REQUEST_COUNTER" not in globals():
        with REGISTRY_LOCK:
            if "REQUEST_COUNTER" not in globals():
                _build_metrics()


_ensure_metrics()


def reset_metrics() -> None:
    """Test helper: reinitialise the registry."""

    global _REGISTRY
    with REGISTRY_LOCK:
        _REGISTRY = CollectorRegistry()
        _build_metrics()


def record_backend_error(backend: str, phase: str) -> None:
    BACKEND_ERROR_COUNTER.labels(backend=backend, phase=phase).inc()


def record_request_completion(
    backend: str,
    *,
    status: str,
    started_at: float,
    usage: Optional["UsageInfo"],
) -> None:
    duration = time.perf_counter() - started_at
    REQUEST_COUNTER.labels(backend=backend, status=status).inc()
    REQUEST_LATENCY.labels(backend=backend).observe(duration)
    if usage:
        if usage.prompt_tokens is not None:
            TOKEN_COUNTER.labels(backend=backend, direction="prompt").inc(
                usage.prompt_tokens
            )
        if usage.completion_tokens is not None:
            TOKEN_COUNTER.labels(backend=backend, direction="completion").inc(
                usage.completion_tokens
            )


class UsageInfo:
    def __init__(
        self,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
    ) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


def registry() -> CollectorRegistry:
    return _REGISTRY


def latest_metrics() -> bytes:
    return generate_latest(_REGISTRY)
