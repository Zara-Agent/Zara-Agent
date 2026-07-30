"""
dns_fallback — resolve hosts the system resolver refuses to.

Why this exists (measured 2026-07-30 on the Pi):

    resolver              api.mangadex.org      graphql.anilist.co
    100.64.0.2       TIMEOUT               rcode=0, 3 answers
    1.1.1.1               rcode=0, 3 answers    rcode=0, 3 answers
    8.8.8.8               rcode=0, 3 answers    rcode=0, 3 answers
    9.9.9.9               rcode=0, 3 answers    rcode=0, 3 answers

The Pi's only nameserver is Tailscale MagicDNS (100.64.0.2), which
forwards to whatever upstream the network hands it. That upstream drops
queries for some domains — MangaDex among them — while answering everything
else, so `getent hosts api.mangadex.org` fails intermittently and requests
dies with NameResolutionError. Public resolvers answer it every time.

The durable fix is to set a global nameserver in the Tailscale admin console;
this module is the in-process workaround so a blocked domain degrades to
"slightly slower" instead of "tool is broken".

How it works: query public resolvers over plain UDP, then register the IPs in
a table consulted by a patched `socket.getaddrinfo`. Because the URL still
carries the real hostname, TLS SNI and certificate verification are unchanged
— this pins the address, it does not weaken the connection. Hosts that are
not registered fall straight through to the original resolver, so installing
the patch is a no-op for everything else in the process.

Usage:

    from utils.dns_fallback import ensure_resolvable
    ensure_resolvable("api.mangadex.org")   # cheap no-op once cached
"""
from __future__ import annotations

import logging
import random
import socket
import struct
import threading
import time

logger = logging.getLogger(__name__)

# Tried in order. Cloudflare first (fastest from this Pi), then Google, then
# Quad9 — three operators, so one being blocked or down is survivable.
_PUBLIC_RESOLVERS = ("1.1.1.1", "8.8.8.8", "9.9.9.9")
_UDP_TIMEOUT = 5
_TTL = 3600.0           # re-resolve hourly; MangaDex's LB IPs are stable

_pinned: dict[str, tuple[float, list[str]]] = {}
_lock = threading.Lock()
_installed = False
_orig_getaddrinfo = socket.getaddrinfo


def _query_a(server: str, name: str) -> list[str]:
    """One DNS A query over UDP. Returns the A records, or [] on any failure."""
    tid = random.randint(0, 65535)
    pkt = struct.pack(">HHHHHH", tid, 0x0100, 1, 0, 0, 0)
    for part in name.split("."):
        if not part:
            continue
        pkt += bytes([len(part)]) + part.encode("ascii")
    pkt += b"\x00" + struct.pack(">HH", 1, 1)   # QTYPE=A, QCLASS=IN

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(_UDP_TIMEOUT)
    try:
        s.sendto(pkt, (server, 53))
        data, _ = s.recvfrom(2048)
    except Exception as e:
        logger.debug("dns_fallback: %s did not answer for %s: %s", server, name, e)
        return []
    finally:
        s.close()

    if len(data) < 12 or struct.unpack(">H", data[:2])[0] != tid:
        return []
    if data[3] & 0x0F:                      # non-zero RCODE
        return []
    qd, an = struct.unpack(">H", data[4:6])[0], struct.unpack(">H", data[6:8])[0]
    if not an:
        return []

    # Walk past the question section, then read each answer RR.
    i = 12
    for _ in range(qd):
        while i < len(data) and data[i]:
            if data[i] & 0xC0 == 0xC0:      # compression pointer
                i += 2
                break
            i += data[i] + 1
        else:
            i += 1
        i += 4                              # QTYPE + QCLASS

    out: list[str] = []
    for _ in range(an):
        if i + 12 > len(data):
            break
        if data[i] & 0xC0 == 0xC0:
            i += 2
        else:
            while i < len(data) and data[i]:
                i += data[i] + 1
            i += 1
        rtype, _rclass, _ttl, rdlen = struct.unpack(">HHIH", data[i:i + 10])
        i += 10
        if rtype == 1 and rdlen == 4:       # A record
            out.append(".".join(str(b) for b in data[i:i + 4]))
        i += rdlen
    return out


def _resolve_public(host: str) -> list[str]:
    for server in _PUBLIC_RESOLVERS:
        ips = _query_a(server, host)
        if ips:
            logger.info("dns_fallback: resolved %s via %s -> %s", host, server, ips)
            return ips
    return []


def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    entry = _pinned.get(host)
    if entry and time.time() - entry[0] < _TTL and entry[1]:
        # Mirror what getaddrinfo returns for an IPv4 TCP host. urllib3 still
        # sees the original hostname in the URL, so SNI and cert checks are
        # unaffected.
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                 (ip, port if isinstance(port, int) else 443))
                for ip in entry[1]]
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


def _install() -> None:
    global _installed
    if _installed:
        return
    socket.getaddrinfo = _patched_getaddrinfo
    _installed = True
    logger.debug("dns_fallback: getaddrinfo patch installed")


def system_can_resolve(host: str) -> bool:
    try:
        _orig_getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)
        return True
    except Exception:
        return False


def ensure_resolvable(host: str, force: bool = False) -> bool:
    """Make `host` resolvable, using a public resolver if the system one can't.

    Returns True if the host is resolvable afterwards (by either route).
    Cheap once warm: a cached pin short-circuits, and when the system resolver
    is healthy this does one normal lookup and nothing else.
    """
    with _lock:
        entry = _pinned.get(host)
        if entry and not force and time.time() - entry[0] < _TTL and entry[1]:
            return True
        if not force and system_can_resolve(host):
            return True
        ips = _resolve_public(host)
        if not ips:
            logger.warning("dns_fallback: no public resolver could resolve %s", host)
            return False
        _pinned[host] = (time.time(), ips)
        _install()
        return True


def pinned_hosts() -> dict[str, list[str]]:
    """Diagnostic: which hosts are currently pinned, and to what."""
    return {h: ips for h, (_ts, ips) in _pinned.items()}
