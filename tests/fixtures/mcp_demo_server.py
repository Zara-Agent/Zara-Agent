"""tests/fixtures/mcp_demo_server.py — a real MCP server, for tests.

Small on purpose: two tools, one of which fails deliberately, so the client
is exercised against a real protocol rather than a mock — including the
error path, which is where a wrapper usually lies about what happened.
"""
import sys
from mcp.server.fastmcp import FastMCP

app = FastMCP("zara-demo")


@app.tool()
def add(a: int, b: int) -> str:
    """Add two integers."""
    return f"sum={a + b}"


@app.tool()
def always_fails(reason: str = "because the test asked") -> str:
    """Raise, so the client's error handling is exercised for real."""
    raise RuntimeError(reason)


if __name__ == "__main__":
    app.run(transport="stdio")
