"""Offline tests for safe TiDB configuration and connectivity handling."""

import socket
import unittest
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

import db as db_module


class TiDBReliabilityTests(unittest.TestCase):
    def test_database_url_hostname_is_parsed_without_exposing_credentials(self):
        self.assertEqual(db_module._database_url.drivername, "mysql+pymysql")
        self.assertEqual(db_module.DATABASE_HOST, "gateway01.ap-northeast-1.prod.aws.tidbcloud.com")

    def test_dns_failure_is_sanitized_and_schema_retry_is_circuit_broken(self):
        error = OperationalError(
            "connect", {}, socket.gaierror(11001, "getaddrinfo failed")
        )

        class FailingMetadata:
            def __init__(self):
                self.attempts = 0
                self.error = error

            def create_all(self, **kwargs):
                self.attempts += 1
                raise self.error

        metadata = FailingMetadata()
        with patch.object(db_module, "_schema_ready", False), \
                patch.object(db_module, "_retry_after", 0.0), \
                patch.object(db_module, "_failure_category", None):
            with self.assertRaises(db_module.DatabaseUnavailable) as first:
                db_module.ensure_schema_initialized(metadata)
            self.assertIn("DNS lookup failed", str(first.exception))
            self.assertNotIn("password", str(first.exception).casefold())
            self.assertEqual(db_module.database_failure_category(), "dns_error")

            with self.assertRaises(db_module.DatabaseUnavailable) as second:
                db_module.ensure_schema_initialized(metadata)
            self.assertIn("DNS lookup failed", str(second.exception))
            self.assertEqual(metadata.attempts, 1)


if __name__ == "__main__":
    unittest.main()
