"""
Middleware: records HTTP request latency and total count in Prometheus.
Attaches a unique X-Request-ID header to every response.
"""
from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.metrics import HTTP_REQUEST_LATENCY, HTTP_REQUESTS_TOTAL


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        t0 = time.perf_counter()
        response: Response = await call_next(request)
        latency = time.perf_counter() - t0

        # Normalise path for label cardinality (avoid /products/{uuid} explosions)
        route = request.scope.get("route")
        path_label = route.path if route else request.url.path

        labels = {
            "method": request.method,
            "endpoint": path_label,
            "status_code": str(response.status_code),
        }

        HTTP_REQUEST_LATENCY.labels(**labels).observe(latency)
        HTTP_REQUESTS_TOTAL.labels(**labels).inc()

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{latency * 1000:.2f}ms"
        return response
