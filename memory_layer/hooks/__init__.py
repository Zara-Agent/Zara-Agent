"""memory_layer/hooks — pre-commit hook + installer.

The pre-commit script (``pre-commit``) is intentionally a bash file,
not a python file, because git invokes it directly without setting up
a venv. The python ``install.py`` is the one piece of code that runs
on the operator's machine to copy the hook into ``.git/hooks``.
"""
