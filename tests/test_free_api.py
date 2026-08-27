"""tests/test_free_api.py — generator + live smoke for the free_api framework.

Gates on importing and asserting symbols (not py_compile, which passes
broken classes). Live smoke calls each spec's fn with a real arg and
asserts a non-❌ string came back — the only honest check for a tool that
wraps a remote API, per the silent-success pattern.
"""
import os
import sys
import unittest

# Make `tools` importable when run from files/tests/
_HERE = os.path.dirname(os.path.abspath(__file__))
_FILES = os.path.dirname(_HERE)
if _FILES not in sys.path:
    sys.path.insert(0, _FILES)

from tools.free_api import SPECS, build_skill, selfcheck  # noqa: E402

LIVE = os.environ.get("ZARA_FREE_API_LIVE", "1") == "1"


class SpecShape(unittest.TestCase):
    def test_selfcheck_all_ok(self):
        sc = selfcheck()
        self.assertEqual(sc["bad"], [], f"bad specs: {sc['bad']}")
        self.assertGreaterEqual(sc["specs"], 3)

    def test_every_spec_has_required_keys(self):
        for s in SPECS:
            for k in ("name", "description", "params", "build", "render",
                      "category"):
                self.assertIn(k, s, f"{s.get('name')} missing {k}")
            self.assertTrue(callable(s["build"]), f"{s['name']} build not callable")
            self.assertTrue(callable(s["render"]), f"{s['name']} render not callable")

    def test_build_skill_returns_fn_and_schema(self):
        for s in SPECS:
            fn, schema = build_skill(s)
            self.assertTrue(callable(fn), f"{s['name']} fn not callable")
            self.assertIn("properties", schema)
            self.assertIn("required", schema)

    def test_build_skill_rejects_bad_spec(self):
        with self.assertRaises(ValueError):
            build_skill({"name": "x", "description": "x", "params": {}})

    def test_names_unique(self):
        names = [s["name"] for s in SPECS]
        self.assertEqual(len(names), len(set(names)), f"duplicate names: {names}")


class EmptyArgs(unittest.TestCase):
    """The framework must return a clean ❌ string, never raise, on bad input."""

    def test_weather_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "weather"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_anime_lookup_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "anime_lookup"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_anime_trace_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "anime_trace"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_shorten_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "shorten"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_food_facts_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "food_facts"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)


@unittest.skipUnless(LIVE, "set ZARA_FREE_API_LIVE=1 to run live smoke")
class LiveSmoke(unittest.TestCase):
    """Real network calls against the no-key APIs."""

    def test_live_weather(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "weather"))
        out = fn({"location": "Mumbai"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"weather failed: {out}")
        self.assertIn("°C", out)

    def test_live_anime_lookup(self):
        # Jikan's public search route is heavily rate-limited and sometimes
        # 504s globally (confirmed 2026-08-11: ?q= 504s while other routes
        # 200). A clean "❌ HTTP 504/503/429" means the framework degraded
        # gracefully — that's a pass. A parse error, 500, or exception is not.
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "anime_lookup"))
        out = fn({"query": "Cowboy Bebop", "kind": "anime", "limit": 3}, ctx=None)
        self.assertIsInstance(out, str)
        transient = any(c in out for c in ("HTTP 504", "HTTP 503", "HTTP 429"))
        if out.startswith("❌"):
            self.assertTrue(transient, f"anime_lookup non-transient failure: {out}")
        else:
            self.assertIn("Cowboy Bebop", out)

    def test_live_anime_trace_url(self):
        # a well-known Cowboy Bebop-ish public screenshot would be ideal, but
        # trace.moe needs a real reachable image; use a stable picsum as a
        # shape check — we only assert it returns a non-❌ string (likely
        # "no match"), proving the HTTP + render path works end to end.
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "anime_trace"))
        out = fn({"image_url": "https://picsum.photos/400/220"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"anime_trace failed: {out}")

    def test_live_shorten(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "shorten"))
        out = fn({"url": "https://example.com/very/long/path/to/share"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"shorten failed: {out}")
        self.assertIn("cleanuri.com", out)

    def test_live_fx(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "fx"))
        out = fn({"from_currency": "USD", "to_currency": "INR", "amount": 100}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"fx failed: {out}")
        self.assertIn("INR", out)

    def test_live_food_facts(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "food_facts"))
        # Coca-Cola Classic — a stable, well-known barcode in the OFF DB
        out = fn({"barcode": "5449000000996"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"food_facts failed: {out}")

    def test_live_space_news(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "space_news"))
        out = fn({"limit": 2}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"space_news failed: {out}")




class EmptyArgsBatch2(unittest.TestCase):
    """Required-arg specs from the second batch must return a clean ❌."""

    def test_wiki_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "wiki"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_book_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "book"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_tv_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "tv"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)

    def test_crypto_empty(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "crypto"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("❌"), out)


@unittest.skipUnless(LIVE, "set ZARA_FREE_API_LIVE=1 to run live smoke")
class LiveSmokeBatch2(unittest.TestCase):
    """Real network calls for the second batch of no-key APIs."""

    def test_live_wiki(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "wiki"))
        out = fn({"query": "Albert Einstein"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"wiki failed: {out}")
        self.assertIn("Einstein", out)

    def test_live_book(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "book"))
        out = fn({"query": "matilda roald dahl", "limit": 2}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"book failed: {out}")
        self.assertIn("openlibrary.org", out)

    def test_live_tv(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "tv"))
        out = fn({"query": "Breaking Bad"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"tv failed: {out}")
        self.assertIn("Breaking Bad", out)

    def test_live_crypto(self):
        # CoinGecko free tier rate-limits (429) under load — a clean transient
        # degradation is a pass, same deal as Jikan.
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "crypto"))
        out = fn({"coin": "btc", "currency": "usd"}, ctx=None)
        self.assertIsInstance(out, str)
        transient = "HTTP 429" in out or "HTTP 503" in out
        if out.startswith("❌"):
            self.assertTrue(transient, f"crypto non-transient failure: {out}")
        else:
            self.assertIn("bitcoin", out)

    def test_live_quake(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "quake"))
        out = fn({"limit": 3, "min_magnitude": 4.5, "days": 2}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"quake failed: {out}")

    def test_live_dog(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "dog"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"dog failed: {out}")
        self.assertIn("images.dog.ceo", out)

    def test_live_advice(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "advice"))
        out = fn({}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"advice failed: {out}")

    def test_live_joke(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "joke"))
        out = fn({"type": "programming"}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"joke failed: {out}")

    def test_live_hn(self):
        fn, _ = build_skill(next(s for s in SPECS if s["name"] == "hn"))
        out = fn({"limit": 3}, ctx=None)
        self.assertIsInstance(out, str)
        self.assertFalse(out.startswith("❌"), f"hn failed: {out}")


if __name__ == "__main__":
    unittest.main(verbosity=2)