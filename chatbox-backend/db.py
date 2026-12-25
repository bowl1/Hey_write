"""Database connections, always bound to one signed-in user."""

import os

import psycopg
from psycopg.rows import dict_row

from tenancy import configure_tenant_connection, validate_runtime_role


def get_connection():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is required to save forms")
    conn = psycopg.connect(url, row_factory=dict_row, connect_timeout=10)
    try:
        validate_runtime_role(conn)
        configure_tenant_connection(conn)
        return conn
    except Exception:
        conn.close()
        raise
