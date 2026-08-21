"""Why is the vector arm empty on ~20% of queries?

The first diagnostic changed two variables at once (timeout 0.6 -> 15.0
AND min_cos 0.45 -> 0.0) and then attributed the result to the threshold.
That is unattributable, and the median best cosine it printed (0.773, far
ABOVE the 0.45 threshold) points the other way.

So isolate. Three probes per failing query, one variable at a time:

    A  timeout=0.6  min_cos=0.45   <- exactly what recall does today
    B  timeout=15.0 min_cos=0.45   <- only the timeout relaxed
    C  timeout=15.0 min_cos=0.0    <- both relaxed

  A empty, B non-empty  => the 0.6s embed timeout is the cause
  A empty, B empty, C non-empty => min_cos=0.45 is the cause
  all empty => genuinely nothing similar in the index

The two diagnoses have opposite fixes (raise the timeout vs lower the
threshold), which is why guessing is not good enough.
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

from known_item import MEM, OLLAMA, sample_targets     # noqa: E402
from memory_layer import recall as _recall             # noqa: E402
from memory_layer.store import Store                   # noqa: E402
from memory_layer.semantic import SemanticIndex        # noqa: E402


def main():
    store = Store(base_dir=MEM)
    store.semantic = SemanticIndex(MEM, ollama_url=OLLAMA)
    targets = sample_targets(store)

    empties = []
    latencies = []
    n = 0
    for entry, content, q in targets:
        n += 1
        t0 = time.perf_counter()
        a = store.semantic.search(q, limit=15)              # live settings
        dt = (time.perf_counter() - t0) * 1000
        latencies.append(dt)
        if not a:
            empties.append((q, dt))

    print(f"queries: {n}")
    print(f"empty at live settings (timeout=0.6, min_cos=0.45): "
          f"{len(empties)} ({100.0 * len(empties) / max(1, n):.1f}%)")
    if latencies:
        latencies.sort()
        print(f"search latency ms: p50={statistics.median(latencies):.0f} "
              f"p90={latencies[int(len(latencies) * 0.9)]:.0f} "
              f"max={latencies[-1]:.0f}")

    if not empties:
        print("nothing to diagnose")
        return 0

    timeout_cause = threshold_cause = truly_empty = 0
    best_cos_when_thresholded = []
    for q, dt_a in empties:
        b = store.semantic.search(q, limit=15, timeout=15.0)          # only timeout
        if b:
            timeout_cause += 1
            continue
        c = store.semantic.search(q, limit=15, timeout=15.0, min_cos=0.0)
        if c:
            threshold_cause += 1
            best_cos_when_thresholded.append(c[0][3])
        else:
            truly_empty += 1

    tot = max(1, len(empties))
    print()
    print(f"  caused by the 0.6s embed TIMEOUT : {timeout_cause} "
          f"({100.0 * timeout_cause / tot:.0f}% of empties)")
    print(f"  caused by min_cos=0.45 THRESHOLD : {threshold_cause} "
          f"({100.0 * threshold_cause / tot:.0f}% of empties)")
    if best_cos_when_thresholded:
        print(f"      best cos when thresholded: "
              f"median {statistics.median(best_cos_when_thresholded):.3f} "
              f"max {max(best_cos_when_thresholded):.3f}")
    print(f"  genuinely nothing similar        : {truly_empty} "
          f"({100.0 * truly_empty / tot:.0f}% of empties)")

    print()
    if timeout_cause > threshold_cause and timeout_cause > truly_empty:
        print("VERDICT: the timeout is the dominant cause. The vector arm is "
              "not being outvoted, it is not voting at all -- and every "
              "fusion measurement so far was taken with it absent on "
              f"~{100.0 * len(empties) / max(1, n):.0f}% of queries.")
    elif threshold_cause >= timeout_cause:
        print("VERDICT: min_cos=0.45 is the dominant cause; the arm ran and "
              "was filtered.")
    else:
        print("VERDICT: mostly genuine misses -- nothing similar in the index.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
