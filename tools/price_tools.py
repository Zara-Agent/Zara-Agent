"""tools/price_tools.py — Zara chat tools over core/price_watch.py."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def track_price_fn(args, *, ctx):
    """Start tracking a product URL's price."""
    from core.price_watch import add
    return add(args.get("url", ""), args.get("name", ""))


def untrack_price_fn(args, *, ctx):
    from core.price_watch import remove
    return remove(args.get("item", ""))


def price_watches_fn(args, *, ctx):
    from core.price_watch import items_list
    return items_list()
