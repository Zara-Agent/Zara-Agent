"""Tiny one-off: AST-parse gateway/gateway.py and print a status line."""
import ast, sys
p = "gateway/gateway.py"
try:
    ast.parse(open(p).read())
    print(f"{p}: OK")
except SyntaxError as e:
    print(f"{p}: SyntaxError line {e.lineno}: {e.msg}")
    sys.exit(1)
