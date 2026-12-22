"""Tests for retracting a stored fact the owner denies.

All facts below are invented. A denied fact must be marked as retracted, or it
keeps being asserted.
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from memory_layer.corrections import (  # noqa: E402
    find_contradicted_fact, apply_correction)

FACTS = """# Explicit Facts

- Robin is a neighbour.
- Owner plays quidditch on Thursdays.
- Owner supports the Nimbus Comets.
- Owner's locker number is 4417. (as of 2030-01-02)
"""


def test_a_hinglish_denial_finds_the_quidditch_fact():
    got = find_contradicted_fact("mai nhi khelta quidditch even on thursdays", FACTS)
    assert got == "- Owner plays quidditch on Thursdays.", got


def test_english_denial_works_too():
    got = find_contradicted_fact("i don't play quidditch", FACTS)
    assert got == "- Owner plays quidditch on Thursdays.", got


def test_unrelated_denial_touches_nothing():
    """A denial about something not in the file must not delete a fact."""
    assert find_contradicted_fact("i don't drink coffee", FACTS) is None


def test_plain_statement_is_not_a_denial():
    """Only an actual contradiction retracts. Mentioning the subject is not one."""
    assert find_contradicted_fact("quidditch is fun to watch", FACTS) is None


def test_does_not_retract_an_existing_negative():
    """The recorded correction itself contains the same word. Re-denying must
    not delete Owner's own correction and reopen the door to the old fact."""
    corrected = FACTS.replace(
        "- Owner plays quidditch on Thursdays.",
        "- CORRECTED: not true — Owner plays quidditch on Thursdays.")
    assert find_contradicted_fact("i don't play quidditch", corrected) is None


def test_ambiguous_match_refuses_to_guess():
    two = ("# Explicit Facts\n\n"
           "- Owner plays croquet on weekends.\n"
           "- Owner watches croquet on weekends.\n")
    assert find_contradicted_fact("i don't do croquet", two) is None


def test_apply_correction_writes_a_negative():
    class FakeBootstrap:
        def __init__(self):
            self.calls = []
            self.text = FACTS

        def read_file(self, name):
            return self.text

        def update_file(self, name, op, old, new):
            self.calls.append((name, op, old, new))
            return True

    b = FakeBootstrap()
    rep = apply_correction("mai nhi khelta quidditch", b, today="2030-01-02")
    assert rep and "quidditch" in rep["retracted"], rep
    name, op, old, new = b.calls[0]
    assert (name, op) == ("explicit.md", "replace"), (name, op)
    assert "not true" in new and "2030-01-02" in new, new


def test_refused_write_reports_nothing():
    """A PII-blocked or failed write must not be reported as a retraction."""
    class Refuses:
        def read_file(self, name):
            return FACTS

        def update_file(self, *a):
            return False

    assert apply_correction("i don't play quidditch", Refuses()) is None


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
    print("all green" if not fails else f"{fails} FAILURE(S)")
    return fails


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
