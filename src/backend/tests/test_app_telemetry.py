"""FastAPI's native OpenTelemetry middleware is enabled by default, and fastapi 0.165.1
calls opentelemetry._logs.get_logger() with three positional arguments that
opentelemetry-api 1.46.0 made keyword-only. The result is a TypeError inside the
middleware on *every* request and websocket upgrade -- HTTP 500 across the whole app,
including 404s, before any route runs. app.py switches the middleware off; these tests
guard that it stays off.
"""

import os

import pytest
from fastapi.testclient import TestClient

_STATIC = os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "static")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(_STATIC),
    reason="backend.app mounts src/frontend/static at import time; build the CSS first",
)


def test_native_telemetry_is_disabled():
    # private attribute, but it is the thing that breaks: enabled() True means the
    # telemetry middleware wraps every request.
    from backend.app import app

    assert app._native_telemetry.enabled() is False


def test_unknown_path_is_404_not_500():
    """The telemetry TypeError fires before routing, so even a miss returns 500."""
    from backend.app import app

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/__definitely_not_a_route__").status_code == 404
