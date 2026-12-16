"""Agent access to trame applications through MCP (Model Context Protocol).

``server.mcp`` is the MCP server of a trame server: it serves the tools,
resources and prompts an application declares, and the objects it exposes,
to agents in other processes through its transports (HTTP, on the same port
as the application) and to agents inside it (``server.mcp.client()``). See
:class:`trame_mcp.core.MCP`.

trame-server creates ``server.mcp`` with this package when it is installed,
through :mod:`trame_mcp.hooks`. Installing it turns nothing on: agent access
stays off until the application or the ``--mcp`` launch flag turns it on.
"""

from trame_common.obj.mcp import Progress

from trame_mcp.client import MCPClient, MCPError
from trame_mcp.content import Blocks, Image
from trame_mcp.core import MCP, MCPDisabledError
from trame_mcp.endpoint import HTTPTransport, claude_command, codex_command
from trame_mcp.permissions import PermissionDeniedError
from trame_mcp.schema import ToolError, ValidationError

__version__ = "1.0.0"

__all__ = [
    "MCP",
    "Blocks",
    "HTTPTransport",
    "Image",
    "MCPClient",
    "MCPDisabledError",
    "MCPError",
    "PermissionDeniedError",
    "Progress",
    "ToolError",
    "ValidationError",
    "claude_command",
    "codex_command",
]
