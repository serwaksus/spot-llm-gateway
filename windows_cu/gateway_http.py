"""Authenticated gateway requests. Never forward a bearer token on redirects."""
import urllib.request
from urllib.parse import urlsplit


def gateway_base(url: str) -> str:
    """Require the operator's explicit, TLS-protected gateway endpoint."""
    if not url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url) or "\\" in url or "?" in url or "#" in url:
        raise ValueError("Invalid gateway URL")
    try:
        p = urlsplit(url)
        port = p.port
    except ValueError:
        raise ValueError("Invalid gateway URL") from None
    if (p.scheme != "https" or not p.hostname or p.username is not None
            or p.password is not None or p.query or p.fragment
            or p.hostname.lower() == "your-gateway.example.com"
            or port == 0):
        raise ValueError("Configure your own HTTPS gateway URL (no credentials, query, or fragment)")
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Even same-origin redirects should be configured explicitly.
        return None


def open_gateway_request(base, path, key, *, data=None, method=None, timeout=60):
    base = gateway_base(base)
    if not path.startswith("/") or path.startswith("//") or "\\" in path or "#" in path:
        raise ValueError("Expected a relative gateway API path")
    if not key or any(c in key for c in "\r\n"):
        raise ValueError("Missing or invalid gateway API key")
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    return urllib.request.build_opener(_NoRedirect()).open(req, timeout=timeout)
