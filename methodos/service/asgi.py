"""ASGI entry point of the hosted service: `uvicorn methodos.service.asgi:app`.

Importing this module configures logging from `METHODOS_LOG_LEVEL` and
`METHODOS_LOG_FORMAT`, then builds the service from environment variables.
It therefore fails closed with `ValueError` when the environment is
malformed or unsafe, for example `METHODOS_ENV=production` without API keys.
Only the ASGI server should import it; every other module of
`methodos.service` is free of import-time side effects.
"""

from __future__ import annotations

from methodos.logs import LoggingConfigurator
from methodos.service.app import ApiApplication

__all__ = ["app"]

LoggingConfigurator.from_env().configure()
app = ApiApplication.from_env().build()
