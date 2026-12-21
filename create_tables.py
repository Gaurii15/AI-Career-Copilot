"""Explicit, non-destructive TiDB schema initialization utility."""

import logging
import sys

from db import Base, DatabaseUnavailable, ensure_schema_initialized
import models  # Register mapped tables with Base.


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

try:
    ensure_schema_initialized(Base.metadata)
except DatabaseUnavailable as exc:
    logging.getLogger(__name__).error("Schema initialization unavailable: %s", exc)
    sys.exit(1)
else:
    print("Existing TiDB tables were retained; any missing mapped tables were created.")
