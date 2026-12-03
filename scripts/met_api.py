"""Minimal, safe client for the MET Career Compass (METch) student API.

The API key is read from the private .env file in the project root and is never
printed, logged or written to any output. Error messages contain only the HTTP
status and endpoint, following the course guidance.
"""

import os
import time
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

from config import ROOT

DEFAULT_BASE_URL = "https://met-employability-services.azurewebsites.net"
DEFAULT_PREFIX = "api/v1/student"


class MetApiError(RuntimeError):
    """Raised for API failures; never includes the key or request headers."""


def _api_root() -> str:
    load_dotenv(ROOT / ".env")
    base = (os.getenv("EMPLOYABILITY_API_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    prefix = (os.getenv("EMPLOYABILITY_API_PATH_PREFIX") or DEFAULT_PREFIX).strip().strip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "https" or not parsed.hostname or parsed.query or parsed.username:
        raise MetApiError("EMPLOYABILITY_API_BASE_URL must be a plain https:// address.")
    return f"{base}/{prefix}"


def _api_key() -> str:
    load_dotenv(ROOT / ".env")
    key = (os.getenv("EMPLOYABILITY_API_KEY") or "").strip()
    if not key:
        raise MetApiError("Set EMPLOYABILITY_API_KEY in the private .env file (see .env.example).")
    return key


_REASONS = {
    401: "missing or invalid API key - check .env",
    403: "key inactive/expired or access denied - contact the instructor",
    404: "endpoint not found - check the path against /api/v1/schema/",
    429: "rate limited - wait before retrying",
}


class MetClient:
    def __init__(self, timeout: int = 120, retries: int = 3, backoff_seconds: float = 5.0):
        self.root = _api_root()
        self.timeout = timeout
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self._session = requests.Session()
        self._session.headers.update({"X-API-Key": _api_key(), "Accept": "application/json"})

    def get(self, endpoint: str, params: dict) -> dict:
        """GET one page. Retries transient server errors (5xx, timeouts)."""
        url = f"{self.root}/{endpoint.strip('/')}/"
        last_status = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self._session.get(url, params=params, timeout=self.timeout,
                                             allow_redirects=False)
            except requests.exceptions.RequestException as exc:
                last_status = type(exc).__name__
            else:
                if response.status_code == 200:
                    return response.json()
                last_status = response.status_code
                if response.status_code < 500:  # client errors will not fix themselves
                    detail = ""
                    try:
                        detail = response.json().get("detail", "")
                    except ValueError:
                        pass
                    reason = _REASONS.get(response.status_code, detail or "request rejected")
                    raise MetApiError(f"HTTP {response.status_code} on /{endpoint}/: {reason}")
            if attempt < self.retries:
                time.sleep(self.backoff_seconds * attempt)
        raise MetApiError(f"/{endpoint}/ failed after {self.retries} attempts "
                          f"(last status: {last_status}). Share only this message with the instructor.")
