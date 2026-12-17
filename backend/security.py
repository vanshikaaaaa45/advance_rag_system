"""
backend/security.py — API authentication, rate limiting, CORS, upload limits,
SSRF protection, and read-only demo session collection management.
"""

from collections import defaultdict, deque
import hmac
import ipaddress
import os
from pathlib import Path
import re
import socket
import threading
import time
from typing import Optional
from urllib.parse import urljoin, urlparse

from fastapi import HTTPException, Request, status
from loguru import logger
import requests

ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".xlsx",
    ".xlsm",
)

DEFAULT_CORS_ORIGINS = ["http://localhost:8501", "http://127.0.0.1:8501"]
DEFAULT_MAX_UPLOAD_MB = 10
DEFAULT_MAX_BATCH_FILES = 5
DEFAULT_RATE_LIMIT_REQUESTS = 30
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_URL_TIMEOUT_SECONDS = 10.0
DEFAULT_URL_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
DEFAULT_URL_MAX_REDIRECTS = 3
DEFAULT_DEMO_SESSION_TTL_SECONDS = 3600

_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "metadata.google.internal"}
_SESSION_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def get_cors_origins() -> list[str]:
    """Read allowed CORS origins from CORS_ORIGINS env var (comma-separated)."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def is_read_only_demo() -> bool:
    """Return True when READ_ONLY_DEMO is enabled (e.g., public HuggingFace Space)."""
    return os.getenv("READ_ONLY_DEMO", "false").strip().lower() in {"1", "true", "yes"}


def get_max_upload_bytes() -> int:
    mb = float(os.getenv("MAX_UPLOAD_MB", str(DEFAULT_MAX_UPLOAD_MB)))
    return max(1024, int(mb * 1024 * 1024))


def get_max_batch_files() -> int:
    return max(1, int(os.getenv("MAX_BATCH_FILES", str(DEFAULT_MAX_BATCH_FILES))))


def _extract_api_key(request: Request) -> str:
    header_key = request.headers.get("X-API-Key", "").strip()
    if header_key:
        return header_key
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return ""


async def require_admin_api_key(request: Request) -> None:
    """FastAPI dependency enforcing ADMIN_API_KEY via X-API-Key or Bearer token."""
    expected = os.getenv("ADMIN_API_KEY", "").strip()
    provided = _extract_api_key(request)
    if not expected or not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin API key.",
        )


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: Optional[int] = None,
        window_seconds: Optional[int] = None,
    ):
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @property
    def max_requests(self) -> int:
        if self._max_requests is not None:
            return self._max_requests
        return max(1, int(os.getenv("RATE_LIMIT_REQUESTS", str(DEFAULT_RATE_LIMIT_REQUESTS))))

    @property
    def window_seconds(self) -> int:
        if self._window_seconds is not None:
            return self._window_seconds
        return max(1, int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", str(DEFAULT_RATE_LIMIT_WINDOW_SECONDS))))

    def reset(self) -> None:
        with self._lock:
            self._requests.clear()

    def check(self, client_id: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        window = self.window_seconds
        limit = self.max_requests
        cutoff = now - window

        with self._lock:
            q = self._requests[client_id]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


rate_limiter = SlidingWindowRateLimiter()


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def enforce_query_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing per-client rate limits on /query."""
    client_ip = get_client_ip(request)
    allowed, retry_after = rate_limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def validate_upload_metadata(filename: str, size_bytes: int, max_bytes: Optional[int] = None) -> None:
    """Validate upload filename extension and byte size."""
    ext = Path((filename or "").strip().lower()).suffix
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file extension '{ext or 'none'}'. "
                f"Allowed: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)}"
            ),
        )
    limit = max_bytes if max_bytes is not None else get_max_upload_bytes()
    if size_bytes > limit:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File '{filename}' exceeds max upload size of {limit} bytes.",
        )


class SSRFError(ValueError):
    """Raised when a URL fails SSRF safety validation."""


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(url: str) -> str:
    """
    Validate that URL uses http/https and resolves only to public IP addresses.
    Blocks loopback, private (RFC1918), link-local (169.254.0.0/16), and reserved ranges.
    """
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SSRFError(f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed.")
    if not parsed.hostname:
        raise SSRFError("URL must include a valid hostname.")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise SSRFError(f"Blocked internal hostname: {hostname}")

    # Direct IP literal check before DNS
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            raise SSRFError(f"Blocked non-public IP address: {hostname}")
        return cleaned
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_info:
        raise SSRFError(f"No DNS records returned for '{hostname}'")

    for entry in addr_info:
        resolved_ip = entry[4][0]
        if _is_forbidden_ip(resolved_ip):
            raise SSRFError(f"Blocked non-public resolved IP '{resolved_ip}' for host '{hostname}'")

    return cleaned


def safe_fetch_url(
    url: str,
    timeout: float = DEFAULT_URL_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_URL_MAX_BYTES,
    max_redirects: int = DEFAULT_URL_MAX_REDIRECTS,
) -> tuple[str, bytes, str]:
    """
    Fetch an external HTTP(S) URL safely with SSRF validation on every redirect,
    strict timeout, and streaming byte limit. Returns (final_url, body_bytes, content_type).
    """
    current_url = validate_safe_url(url)
    session = requests.Session()
    headers = {"User-Agent": "TraceRAG-Bot/1.0"}

    for _ in range(max_redirects + 1):
        resp = session.get(
            current_url,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        if resp.is_redirect or resp.is_permanent_redirect:
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise SSRFError("Redirect response missing Location header.")
            next_url = urljoin(current_url, location)
            current_url = validate_safe_url(next_url)
            continue

        resp.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise SSRFError(f"Response body exceeded maximum size of {max_bytes} bytes.")
                chunks.append(chunk)
        finally:
            resp.close()

        return current_url, b"".join(chunks), resp.headers.get("Content-Type", "")

    raise SSRFError(f"Exceeded maximum redirects ({max_redirects}).")


def sanitize_session_collection_name(session_id: str) -> str:
    """Build a valid ChromaDB collection name (3-63 chars, alphanumeric/underscore/hyphen)."""
    cleaned = _SESSION_ID_RE.sub("_", (session_id or "anon").strip())[:40].strip("_-")
    if not cleaned:
        cleaned = "anon"
    return f"demo_session_{cleaned}"


class SessionCollectionManager:
    """Tracks per-session demo collections with TTL and lazy expiration cleanup."""

    def __init__(self, ttl_seconds: int = DEFAULT_DEMO_SESSION_TTL_SECONDS):
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, float] = {}
        self._lock = threading.Lock()

    def touch(self, session_id: str) -> str:
        col_name = sanitize_session_collection_name(session_id)
        with self._lock:
            self._sessions[col_name] = time.time() + self.ttl_seconds
        return col_name

    def is_active(self, session_id: str) -> bool:
        col_name = sanitize_session_collection_name(session_id)
        with self._lock:
            expires_at = self._sessions.get(col_name)
            return expires_at is not None and expires_at > time.time()

    def cleanup_expired(self, chroma_client=None) -> list[str]:
        now = time.time()
        expired: list[str] = []
        with self._lock:
            for col_name, expires_at in list(self._sessions.items()):
                if expires_at <= now:
                    expired.append(col_name)
                    del self._sessions[col_name]
        if chroma_client is not None:
            for col_name in expired:
                try:
                    chroma_client.delete_collection(col_name)
                    logger.info(f"Expired demo session collection deleted: {col_name}")
                except Exception:
                    pass
        return expired


demo_session_manager = SessionCollectionManager()
