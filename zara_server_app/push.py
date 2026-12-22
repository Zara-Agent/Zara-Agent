"""VAPID keys and Web Push delivery."""

import base64
import json
import os
from typing import Dict, Optional
from zara_server_app.config import ZARA_PUBLIC_URL, _VAPID_FILE, logger
from urllib.parse import urlparse


_vapid_private: Optional[str] = None
_vapid_public:  Optional[str] = None


# ── VAPID keys ────────────────────────────────────────────────────────────────

def _init_vapid() -> None:
    """
    Load or generate VAPID key pair.
    Keys are stored as raw base64url-encoded bytes (no PEM):
      private key  = 32-byte EC scalar
      public key   = 65-byte uncompressed EC point (0x04 prefix)
    Apple Web Push requires the 'aud' claim set to the push endpoint origin,
    not a hardcoded value — handled in _send_push_to_sub().
    """
    global _vapid_private, _vapid_public

    if _VAPID_FILE.exists():
        try:
            data = json.loads(_VAPID_FILE.read_text())
            _vapid_private = data["private"]
            _vapid_public  = data["public"]
            logger.info("VAPID keys loaded from disk")
            return
        except Exception:
            pass

    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.backends import default_backend

        priv = ec.generate_private_key(ec.SECP256R1(), default_backend())
        priv_int   = priv.private_numbers().private_value
        priv_bytes = priv_int.to_bytes(32, "big")
        pub_nums   = priv.public_key().public_numbers()
        pub_bytes  = b"\x04" + pub_nums.x.to_bytes(32, "big") + pub_nums.y.to_bytes(32, "big")

        _vapid_private = base64.urlsafe_b64encode(priv_bytes).rstrip(b"=").decode()
        _vapid_public  = base64.urlsafe_b64encode(pub_bytes).rstrip(b"=").decode()

        _VAPID_FILE.write_text(json.dumps({
            "private": _vapid_private,
            "public":  _vapid_public,
        }))
        logger.info("Generated new VAPID key pair")
    except ImportError:
        logger.warning("cryptography not installed — VAPID unavailable. pip install cryptography")
    except Exception as e:
        logger.error(f"VAPID key generation failed: {e}")


# ── Push sender ───────────────────────────────────────────────────────────────

def _vapid_private_pem() -> Optional[str]:
    """
    Convert raw base64url private key scalar → PKCS8 PEM.
    pywebpush requires PKCS8 (-----BEGIN PRIVATE KEY-----), not SEC1.
    """
    if not _vapid_private:
        return None
    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PrivateFormat, NoEncryption,
        )
        from cryptography.hazmat.backends import default_backend

        padded   = _vapid_private + "=" * (-len(_vapid_private) % 4)
        priv_int = int.from_bytes(base64.urlsafe_b64decode(padded), "big")
        priv_key = ec.derive_private_key(priv_int, ec.SECP256R1(), default_backend())
        # PKCS8 = "BEGIN PRIVATE KEY" — what pywebpush/cryptography expects
        return priv_key.private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()
        ).decode()
    except Exception as e:
        logger.error(f"VAPID PEM conversion failed: {e}")
        return None


async def _send_push_to_sub(sub: Dict, payload: Dict) -> Optional[bool]:
    """
    Send a Web Push via pywebpush webpush() using a temp PEM file.
    Writing to a tempfile sidesteps all in-memory key format issues.

    Returns:
        True  — delivered
        False — transient failure (keep sub)
        None  — 404/410 expired (delete sub)
    """
    if not _vapid_private or not _vapid_public:
        return False

    endpoint  = sub.get("endpoint", "")
    parsed    = urlparse(endpoint)
    aud       = f"{parsed.scheme}://{parsed.netloc}"
    admin_sub = f"mailto:admin@{urlparse(ZARA_PUBLIC_URL).netloc}"

    try:
        import tempfile
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import (
            Encoding, PrivateFormat, NoEncryption,
        )
        from cryptography.hazmat.backends import default_backend
        from pywebpush import webpush, WebPushException

        # Build PKCS8 PEM and write to temp file — pywebpush file path API
        # is the most reliable way to pass the key across pywebpush versions
        padded   = _vapid_private + "=" * (-len(_vapid_private) % 4)
        priv_int = int.from_bytes(base64.urlsafe_b64decode(padded), "big")
        priv_key = ec.derive_private_key(priv_int, ec.SECP256R1(), default_backend())
        pem_bytes = priv_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())

        with tempfile.NamedTemporaryFile(suffix=".pem", delete=False) as tf:
            tf.write(pem_bytes)
            pem_path = tf.name

        try:
            webpush(
                subscription_info  = sub,
                data               = json.dumps(payload),
                vapid_private_key  = pem_path,
                vapid_claims       = {"sub": admin_sub, "aud": aud},
                ttl                = 86400,
                timeout            = 8,
            )
            return True
        finally:
            try:
                os.unlink(pem_path)
            except Exception:
                pass

    except ImportError:
        logger.warning("pywebpush not installed — pip install pywebpush")
        return False
    except Exception as e:
        resp   = getattr(e, "response", None)
        status = getattr(resp, "status_code", None) if resp is not None else None
        body   = ""
        try:
            body = resp.text[:400] if resp is not None else ""
        except Exception:
            pass
        logger.error(
            f"Push FAILED | status={status} | endpoint={endpoint[:60]}\n"
            f"  error: {e} | body: {body} | aud: {aud}"
        )
        if status in (404, 410):
            return None
        return False
