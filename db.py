"""TiDB engine configuration and safe, lazy schema initialization."""

import logging
import os
import socket
import threading
import time

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker


load_dotenv()
LOGGER = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
CA_PATH = os.getenv("TIDB_CA_PATH")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL is not set. Check the project .env configuration.")
if not CA_PATH or not os.path.isfile(CA_PATH):
    raise ValueError("TIDB_CA_PATH is missing or the configured CA file does not exist.")

try:
    _database_url = make_url(DATABASE_URL)
except Exception:
    raise ValueError("DATABASE_URL is not a valid SQLAlchemy database URL.") from None

# Keep connection parameters out of diagnostics. The hostname is retained only
# for safe, credential-free status messages and logs.
DATABASE_HOST = _database_url.host or "configured TiDB host"
engine = create_engine(
    _database_url,
    pool_pre_ping=True,
    pool_recycle=1800,
    connect_args={
        "ssl_ca": CA_PATH,
        "ssl_verify_cert": True,
        "ssl_verify_identity": True,
        "connect_timeout": 5,
    },
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

_health_lock = threading.Lock()
_schema_lock = threading.Lock()
_schema_ready = False
_retry_after = 0.0
_failure_category = None
DB_RETRY_COOLDOWN_SECONDS = 20


class DatabaseUnavailable(RuntimeError):
    """Raised when TiDB is known to be unreachable or schema init failed."""


def _is_connectivity_error(error):
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (socket.gaierror, TimeoutError, ConnectionError)):
            return True
        text = str(current).casefold()
        if any(marker in text for marker in (
            "getaddrinfo failed", "name or service not known", "temporary failure in name resolution",
            "nodename nor servname", "can't connect to mysql server", "connection refused",
            "connection timed out", "network is unreachable", "errno 11001", "errno 2003", "errno 2005",
        )):
            return True
        current = getattr(current, "orig", None) or getattr(current, "__cause__", None)
    return False


def _category(error):
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, socket.gaierror) or "getaddrinfo failed" in str(current).casefold():
            return "dns_error"
        current = getattr(current, "orig", None) or getattr(current, "__cause__", None)
    return "connectivity_error"


def database_retry_active():
    with _health_lock:
        return time.monotonic() < _retry_after


def database_failure_category():
    with _health_lock:
        return _failure_category


def record_database_failure(error):
    """Open a short circuit only for network failures, without logging details."""
    global _retry_after, _failure_category
    if not _is_connectivity_error(error):
        return "database_error"
    category = _category(error)
    with _health_lock:
        newly_open = time.monotonic() >= _retry_after
        _retry_after = time.monotonic() + DB_RETRY_COOLDOWN_SECONDS
        _failure_category = category
    if newly_open:
        LOGGER.warning(
            "Database connection unavailable driver=%s host=%s error_category=%s retry_after_seconds=%s",
            _database_url.drivername, DATABASE_HOST, category, DB_RETRY_COOLDOWN_SECONDS,
        )
    return category


@event.listens_for(engine, "handle_error")
def _observe_database_error(exception_context):
    original = exception_context.original_exception
    record_database_failure(original)


@event.listens_for(engine, "connect")
def _observe_database_recovery(dbapi_connection, connection_record):
    global _retry_after, _failure_category
    with _health_lock:
        _retry_after = 0.0
        _failure_category = None


def ensure_schema_initialized(metadata):
    """Create missing mapped tables once, lazily, without touching existing data."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        if database_retry_active():
            category = database_failure_category() or "connectivity_error"
            raise DatabaseUnavailable(_user_message(category)) from None
        try:
            metadata.create_all(bind=engine, checkfirst=True)
        except Exception as exc:
            category = record_database_failure(exc)
            if category == "database_error":
                global _retry_after, _failure_category
                with _health_lock:
                    _retry_after = time.monotonic() + DB_RETRY_COOLDOWN_SECONDS
                    _failure_category = category
            raise DatabaseUnavailable(_user_message(category)) from None
        _schema_ready = True


def _user_message(category):
    if category == "dns_error":
        return (
            f"TiDB DNS lookup failed for {DATABASE_HOST}. Check the laptop's network/DNS or TiDB hostname, "
            "then retry in about 20 seconds. No database change was confirmed."
        )
    if category == "database_error":
        return "TiDB could not initialize the mapped tables. Check database permissions and schema access; no successful schema change was confirmed. Retry in about 20 seconds."
    return "TiDB is temporarily unreachable. Check network access and the configured connection, then retry shortly. No database change was confirmed."


def database_unavailable_message():
    category = database_failure_category() or "connectivity_error"
    return _user_message(category)
