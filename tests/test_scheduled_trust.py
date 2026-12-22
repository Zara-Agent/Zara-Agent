"""Tests for the scheduled-agent trust check.

Regression target, measured on the live Pi 2026-08-06 10:00: qwen3.5:cloud
returned HTTP 500, the gateway degraded to the local 0.6b model with tools
dropped, and that model invented a one-line "briefing" which was archived as
status=success and delivered to Owner.
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from cron.scheduled_agents import _untrustworthy  # noqa: E402

NEWS = "Give Owner a briefing of the biggest ML/AI RESEARCH news from the last ~12 hours"
THINK = "Think through the trade-offs of sqlite vs postgres for the job pipeline"


def R(output, status="success", tool_calls=0):
    return type("R", (), {"output": output, "status": status,
                          "tool_calls": tool_calls, "rounds": 1})()


def test_the_actual_fabrication_is_caught():
    """The verbatim 10:00 output that shipped as a real briefing."""
    bad = ("The biggest ML/AI research news from the last 12 hours is the "
           "latest breakthrough in quantum machine learning. Let me know if "
           "you need more details!")
    why = _untrustworthy(R(bad, tool_calls=0), NEWS)
    assert why and "no tool calls" in why, why


def test_real_briefing_passes():
    why = _untrustworthy(R("# ML brief\n\n1. ...long real content...", tool_calls=4), NEWS)
    assert why is None, why


def test_empty_is_caught():
    assert _untrustworthy(R("   ", tool_calls=3), NEWS) == "empty output"


def test_error_status_is_caught():
    assert _untrustworthy(R("boom", status="error", tool_calls=2), NEWS) == "status=error"


def test_agent_that_does_not_report_tools_is_not_flagged():
    """researcher/Zoya never sets tool_calls, so it arrives as None.

    A previous version defaulted the field to 0, which read as "did no work"
    and would have blocked EVERY Zoya briefing permanently -- including the
    real cited one she filed at 10:01 on 2026-08-06. None means unknown, and
    unknown is not a failure.
    """
    real_briefing = "# Tech Briefing\n\nNintendo confirmed ... [1] Oracle ... [2]"
    assert _untrustworthy(R(real_briefing, tool_calls=None), NEWS) is None


def test_non_research_task_may_use_zero_tools():
    """A reasoning task legitimately needs no tools -- must not be flagged,
    or every such scheduled task would retry three times for nothing."""
    assert _untrustworthy(R("postgres, because ...", tool_calls=0), THINK) is None


def test_research_keywords_match_real_scheduled_tasks():
    """Both live scheduled tasks must be recognised as research."""
    live = [
        NEWS,
        "Give 3 short bullets of the most important AI news since yesterday",
        "search for the biggest/breakthrough ML or AI research news",
    ]
    for t in live:
        assert _untrustworthy(R("made up", tool_calls=0), t), t


def _run_all():
    fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                f()
                print(f"  PASS {n}")
            except AssertionError as e:
                fails += 1
                print(f"  FAIL {n}: {e}")
    print("FAILURES:" if fails else "all green", fails or "")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
