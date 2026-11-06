"""Refuse URLs that point at this machine or private networks (SSRF guard).

2026-11-06 security review: read_file and the recruiter's web_fetch accept
model-chosen URLs; page text can prompt-inject a fetch of internal services
(factory :7123, dashboards, cloud metadata). Only public http(s) is allowed."""
import ipaddress
import socket
from urllib.parse import urlsplit


def unsafe_url_reason(url: str) -> str:
    """'' if the URL is a public http(s) URL, else why it is refused."""
    try:
        u = urlsplit(str(url).strip())
    except Exception:  # noqa: BLE001
        return "unparseable URL"
    if u.scheme not in ("http", "https"):
        return f"scheme {u.scheme!r} not allowed"
    if "@" in (u.netloc or ""):
        return "credentials/@ in URL not allowed"
    host = u.hostname or ""
    if not host:
        return "no host"
    try:
        infos = socket.getaddrinfo(host, u.port or (443 if u.scheme == "https" else 80))
    except Exception as e:  # noqa: BLE001
        return f"cannot resolve {host}: {e}"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified
                or ip in ipaddress.ip_network("100.64.0.0/10")):  # tailscale/CGNAT
            return f"{host} resolves to internal address {ip}"
    return ""
