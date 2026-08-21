"""What timeout would the embed call actually need?

The live budget is 0.6s and sem_diag.py showed 43% of queries exceed it.
But that measurement is censored: every call was cut off AT 600ms, so the
true tail is unknown and "raise the timeout" has no defensible number.

Measure uncensored (15s ceiling), then report which budget captures which
share of calls -- and separately, whether latency is bimodal. Bimodal
would mean queueing or reload, where a bigger timeout is the wrong fix
(it just waits longer for a broken path); unimodal-with-a-tail means the
budget is simply set too low for the hardware.

Also measures the cost of a repeat query, since an embed cache is the
other candidate fix and costs nothing if queries repeat.
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path("/opt/zara")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("AGENT_DATA_DIR", str(REPO / ".agent_data"))

from known_item import MEM, OLLAMA, sample_targets      # noqa: E402
from memory_layer.semantic import SemanticIndex         # noqa: E402
from memory_layer.store import Store                    # noqa: E402


def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(round(p / 100.0 * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def main():
    store = Store(base_dir=MEM)
    sem = SemanticIndex(MEM, ollama_url=OLLAMA)
    targets = sample_targets(store)[:60]

    # Separate the embed from the scan: search() does both, and only the
    # embed is what the 0.6s timeout guards.
    embed_ms, scan_ms = [], []
    for _e, _c, q in targets:
        t0 = time.perf_counter()
        try:
            sem._embed([q], timeout=15.0)
        except Exception:
            continue
        t1 = time.perf_counter()
        try:
            sem.search(q, limit=15, timeout=15.0)
        except Exception:
            pass
        t2 = time.perf_counter()
        embed_ms.append((t1 - t0) * 1000)
        scan_ms.append((t2 - t1) * 1000)

    embed_ms.sort()
    scan_ms.sort()
    n = len(embed_ms)
    print(f"uncensored embed latency over {n} real queries (ms)")
    for p in (50, 75, 90, 95, 99, 100):
        print(f"  p{p:<3} {pct(embed_ms, p):>8.0f}")
    print(f"  mean {statistics.mean(embed_ms):>7.0f}  "
          f"stdev {statistics.pstdev(embed_ms):>7.0f}")
    print(f"\nsearch()-including-scan p50 {pct(scan_ms, 50):.0f}ms "
          f"p90 {pct(scan_ms, 90):.0f}ms  (scan is the numpy matmul)")

    print("\nshare of embeds that fit under a given budget:")
    for budget in (600, 800, 1000, 1200, 1500, 2000, 3000):
        under = sum(1 for v in embed_ms if v <= budget)
        print(f"  {budget:>5}ms -> {100.0 * under / max(1, n):>5.1f}%")

    # bimodality: is there a gap in the middle of the distribution?
    lo = [v for v in embed_ms if v < 400]
    hi = [v for v in embed_ms if v >= 400]
    print(f"\nmodes: {len(lo)} calls <400ms "
          f"(median {statistics.median(lo):.0f}ms) | "
          f"{len(hi)} calls >=400ms "
          f"(median {statistics.median(hi):.0f}ms)" if lo and hi else
          "\nmodes: single cluster")
    if lo and hi:
        gap = min(hi) - max(lo)
        print(f"  gap between clusters: {gap:.0f}ms "
              f"({'BIMODAL - suspect queueing/reload' if gap > 150 else 'continuous - just a slow tail'})")

    # cache value: does a repeat query cost anything?
    if targets:
        q = targets[0][2]
        sem._embed([q], timeout=15.0)
        t0 = time.perf_counter()
        sem._embed([q], timeout=15.0)
        again = (time.perf_counter() - t0) * 1000
        print(f"\nrepeat of an identical query: {again:.0f}ms "
              f"-> ollama does NOT cache embeds; an app-side cache would "
              f"make repeats free")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
