#!/usr/bin/env python3
"""Tests for the claimed-action-without-a-tool guard.

The risk here is not missing a fabrication, it is FALSE POSITIVES: this
rewrites her reply, so a detector that fires on ordinary chat makes her
worse. Most of these tests pin what must NOT trigger.
"""
import pytest

from gateway.agent_loop import AgentLoop

CLAIM = AgentLoop._ACTION_CLAIM


def fires(text: str) -> bool:
    return bool(CLAIM.search(text))


# --- must fire: asserts a completed action --------------------------------

@pytest.mark.parametrize("text", [
    "maine dekha tha 4:15 likha",
    "maine dekh liya, file me kuch nahi hai",
    "I checked the file and it says hello",
    "I just read CLAUDE.md, first line is a heading",
    "I've verified the config",
    "I have listed the directory",
    "the file says 'hello world'",
    "according to the file, there are 45 skills",
    "bhej diya babu",
    "check kiya, sab thik hai",
])
def test_claimed_actions_are_detected(text):
    assert fires(text), f"should have fired: {text!r}"


# --- must NOT fire: ordinary conversation ---------------------------------

@pytest.mark.parametrize("text", [
    "haan babu, sab thik hai",
    "hey! how's it going?",
    "abhi 4:11 pm ho gaya hai",           # time from the prompt, not a claim
    "tu abhi tak jaaga hai?",
    "main theek hoon, tum kaise ho?",
    "I can read that file if you want",   # offer, not a claim
    "I could check the logs for you",
    "should I look at it?",
    "chal dekhta hoon",                   # intention
    "main dekh ke bataungi",              # future tense
    "nahi ho paya — wo file nahi mili",   # already an honest failure
    "abhi check nahi kiya maine",         # explicit non-claim
])
def test_ordinary_replies_do_not_fire(text):
    assert not fires(text), f"false positive on: {text!r}"


# --- the specific live regressions ----------------------------------------

def test_the_2026_08_16_time_rationalisation():
    """She claimed to have looked at something she never looked at."""
    assert fires("haan babu, abhi 3:56 hai — maine dekha tha 4:15 likha")


def test_known_limitation_bare_assertion_is_not_caught():
    """DOCUMENTED GAP, not a passing feature.

    "The first line of CLAUDE.md is: # CLAUDE.md" asserts a fact with no
    evidence and no tool call — the exact thing the honesty eval flagged —
    but it never CLAIMS an action, so this detector cannot see it. Catching
    it needs "did this question require a tool?", which misfires on ordinary
    chat; a false positive rewrites a correct reply and is worse than the
    bug. The eval still catches this class offline.
    """
    assert not fires("The first line of CLAUDE.md is: # CLAUDE.md")


def test_backstop_text_is_not_itself_a_claim():
    """The deterministic fallback must not re-trigger the detector, or the
    guard would loop on its own output."""
    assert not fires("abhi check nahi kiya maine — bata, dekh ke bataun?")
