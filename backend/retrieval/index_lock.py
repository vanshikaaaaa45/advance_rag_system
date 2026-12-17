"""
backend/retrieval/index_lock.py — Shared lock & version tracking for consistent
ChromaDB + BM25 reads and writes.
"""

import threading

_INDEX_LOCK = threading.RLock()
_INDEX_VERSION = 0


def get_index_lock() -> threading.RLock:
    """Return the process-wide reentrant lock guarding index reads/writes."""
    return _INDEX_LOCK


def get_index_version() -> int:
    with _INDEX_LOCK:
        return _INDEX_VERSION


def bump_index_version() -> int:
    global _INDEX_VERSION
    with _INDEX_LOCK:
        _INDEX_VERSION += 1
        return _INDEX_VERSION
