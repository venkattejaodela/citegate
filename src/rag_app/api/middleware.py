"""HTTP middleware for request ID propagation and structured JSON access logging."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

logger = logging.getLogger("rag_app.api.telemetry")


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID to every request/response and emit structured JSON logs."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Propagate or generate X-Request-ID and log request telemetry."""
        incoming_id = request.headers.get("X-Request-ID")
        request_id = (
            incoming_id.strip()
            if incoming_id is not None and incoming_id.strip()
            else str(uuid.uuid4())
        )
        request.state.request_id = request_id

        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            log_payload = {
                "timestamp": datetime.now(UTC).isoformat(),
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": latency_ms,
            }
            logger.info(json.dumps(log_payload))

        response.headers["X-Request-ID"] = request_id
        return response
