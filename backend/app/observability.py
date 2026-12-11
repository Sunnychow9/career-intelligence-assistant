"""Structured JSON logs + a tiny in-process metrics registry.

In production these would go to OpenTelemetry / CloudWatch / Langfuse; locally,
one JSON line per event is enough to debug and to grep.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections import defaultdict
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(logger: logging.Logger, msg: str, **fields: object) -> None:
    logger.info(msg, extra={"fields": fields})


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


class Metrics:
    """Counters and simple latency summaries, exposed at GET /api/metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, float] = defaultdict(float)
        self.latencies: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self.counters[name] += value

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            bucket = self.latencies[name]
            bucket.append(seconds)
            if len(bucket) > 1000:
                del bucket[: len(bucket) - 1000]

    def snapshot(self) -> dict:
        with self._lock:
            lat = {}
            for name, xs in self.latencies.items():
                s = sorted(xs)
                if s:
                    lat[name] = {
                        "count": len(s),
                        "p50_ms": round(1000 * s[len(s) // 2], 1),
                        "p95_ms": round(1000 * s[min(len(s) - 1, int(len(s) * 0.95))], 1),
                    }
            return {"counters": dict(self.counters), "latency": lat}


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self.start


metrics = Metrics()
