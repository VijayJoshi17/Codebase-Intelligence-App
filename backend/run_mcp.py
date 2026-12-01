"""Starts the MCP server from any working directory: ``python backend/run_mcp.py``.

MCP clients launch servers from their own working directory, so this puts ``backend/`` on the
import path before importing the app. See "MCP server" in the README.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.mcp_server import main  # noqa: E402

if __name__ == "__main__":
    main()
