"""
stickers.py — Lazily loads and caches Telegram sticker packs.
Call load() once after Telethon connects, then use get() to pick a random sticker.
"""
import logging
import random
from typing import List, Optional

from core.config import STICKER_PACK_NORMAL

logger = logging.getLogger(__name__)


class StickerCache:
    def __init__(self):
        self._normal: List = []
        self._loaded = False

    async def load(self, client):
        """Fetch all packs from Telegram. Tolerates individual pack failures."""
        from telethon.tl.functions.messages import GetStickerSetRequest
        from telethon.tl.types import InputStickerSetShortName

        async def _fetch(slug: str) -> List:
            try:
                result = await client(GetStickerSetRequest(
                    stickerset=InputStickerSetShortName(slug),
                    hash=0,
                ))
                docs = result.documents
                logger.info(f"Sticker pack loaded: {slug} ({len(docs)} stickers)")
                return docs
            except Exception as e:
                logger.warning(f"Sticker pack failed: {slug} — {e}")
                return []

        self._normal = await _fetch(STICKER_PACK_NORMAL)
        self._loaded = True
        logger.info(
            f"Sticker cache ready: {len(self._normal)} normal stickers cached"
        )

    def get(self, category: str = "normal") -> Optional[object]:
        """Return a random sticker Document, or None if cache is empty."""
        pool = self._normal
        return random.choice(pool) if pool else None

    @property
    def loaded(self) -> bool:
        return self._loaded
