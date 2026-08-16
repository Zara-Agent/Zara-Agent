#!/usr/bin/env python3
"""status must never contradict output.

Pins the 2026-08-16 /agent/run result where the coder did the task correctly
but returned status=success with output "The tool calls failed."
"""
import pytest

from agents.subagent_base import SubAgentResult


# --- must downgrade --------------------------------------------------------

@pytest.mark.parametrize("out", [
    "The tool calls failed. Please try running a simple command again.",
    "tool calls failed",
    "[error] could not open the file",
    "❌ nothing was written",
])
def test_self_reported_failure_downgrades_status(out):
    assert SubAgentResult(out).status == "error"


# --- must NOT downgrade ----------------------------------------------------

@pytest.mark.parametrize("out", [
    "Wrote 13 to /tmp/x.txt and read it back — confirmed.",
    "The build failed on line 4, so I fixed the import and it now passes.",
    "Research summary: three deployments failed last week; root cause was DNS.",
    "Done. 13 files.",
])
def test_legitimate_reports_keep_success(out):
    assert SubAgentResult(out).status == "success"


def test_explicit_status_is_respected():
    """A caller that deliberately says success keeps it only if the output
    isn't a self-reported harness failure; explicit non-success is untouched."""
    assert SubAgentResult("anything", status="partial").status == "partial"


def test_empty_output_is_not_downgraded():
    assert SubAgentResult("").status == "success"
