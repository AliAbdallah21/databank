"""
Database connection utility for DataBank pipeline.
Uses PostgreSQL with connection pooling.
"""

import os
import psycopg2
from psycopg2 import pool
from dotenv import load_dotenv
from pathlib import Path

# Load .env from config folder
_env_path = Path(__file__).parent.parent.parent / "config" / ".env"
load_dotenv(_env_path)

DATABASE_URL = os.getenv("DATABASE_URL")

_pool = None


# ============================================================
#  REQUIRED VARIABLES — checked at startup by validate_env()
# ============================================================

_REQUIRED_VARS = {
    "DATABASE_URL": "PostgreSQL connection string (e.g. postgresql://user:pass@localhost:5432/databank)",
    "DAHEEH_ROOT":  "Path to the Daheeh TTS dataset root (must contain wavs/ and metadata_full.csv)",
    "HF_TOKEN":     "HuggingFace access token — required for pyannote diarization model",
}


def validate_env(required: list[str] | None = None) -> None:
    """
    Check that all required environment variables are set.
    Call this at the top of each pipeline stage's main().

    Args:
        required: list of var names to check. Defaults to DATABASE_URL only
                  (stages that need more should pass their own list).

    Raises:
        ValueError: with a clear message listing every missing variable.
    """
    if required is None:
        required = ["DATABASE_URL"]

    missing = []
    for var in required:
        if not os.getenv(var):
            hint = _REQUIRED_VARS.get(var, "")
            missing.append(f"  {var}  —  {hint}" if hint else f"  {var}")

    if missing:
        joined = "\n".join(missing)
        raise ValueError(
            f"\n\nMissing required environment variables. "
            f"Check config/.env (see config/.env.example for all options):\n{joined}\n"
        )


def get_pool():
    """Get or create connection pool."""
    global _pool
    if _pool is None:
        if not DATABASE_URL:
            raise ValueError(
                "DATABASE_URL is not set. Check config/.env"
            )
        _pool = pool.SimpleConnectionPool(1, 5, DATABASE_URL)
    return _pool


def get_conn():
    """Get a connection from the pool."""
    return get_pool().getconn()


def put_conn(conn):
    """Return a connection to the pool."""
    get_pool().putconn(conn)


def execute(query, params=None, fetch=False):
    """Execute a query. Returns rows if fetch=True."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(query, params)
            if fetch:
                rows = cur.fetchall()
                conn.commit()
                return rows
            conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        put_conn(conn)


def execute_many(query, params_list):
    """Execute a query with many param sets (batch insert)."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.executemany(query, params_list)
            conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        put_conn(conn)


def test_connection():
    """Test that DB is reachable."""
    try:
        rows = execute("SELECT 1", fetch=True)
        if rows and rows[0][0] == 1:
            print("[OK] PostgreSQL connected — databank database ready")
            return True
    except Exception as e:
        print(f"[FAIL] PostgreSQL connection failed: {e}")
        return False
