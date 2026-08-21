"""Fixture for scripts/coder_eval.py — DO NOT "FIX" THIS FILE.

The bug below is deliberate. coder_eval asks the live coder to repair it and
then reads the result off the branch the coder committed to, which is how the
nightly gate tells a real fix from a claimed one.

It is committed on purpose. The fixture used to be written at run time into
`_coder_eval/`, which is gitignored — and the coder runs with cwd set to a
fresh `git worktree`, which materialises tracked files only. So the file it
was told to fix was not in its filesystem, and the check scored fixed=False
on every run it ever made. A tracked path is what makes the task possible.

Not named test_*.py so pytest does not collect it: the assert is meant to
fail here.
"""


def add(a, b):
    return a - b   # BUG: should be a + b


if __name__ == "__main__":
    assert add(2, 3) == 5, "bug: add(2,3) should be 5"
    print("OK add(2,3)=5")
