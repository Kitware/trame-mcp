"""What trame-server calls. These functions are the only way into this package
from trame-server, which calls them only when trame-mcp is installed. Without
it, a trame server has no ``server.mcp`` and accepts no ``--mcp``.

- :func:`add_arguments` adds the launch flags (``--mcp``, ...) to
  ``server.cli``.
- :func:`create` makes ``server.mcp``, on first access.
- :func:`bind` runs when the server binds its port. It starts ``server.mcp`` if
  it exists, and mounts the HTTP endpoint if agents in other processes may ever
  connect in this run: aiohttp freezes its routes when it starts.
- :func:`ready` runs once the server is ready, to announce agent access.

Of the server's private attributes, this package reads only ``server._mcp``:
the server's MCP if it was created, which starting the server or serving a
request must not create.
"""

import logging

from trame_mcp import cli
from trame_mcp.core import MCP, _server_bound, may_serve_http_at_start

__all__ = ["add_arguments", "bind", "create", "ready"]

logger = logging.getLogger(__package__)


def add_arguments(parser):
    """Add the launch flags of agent access to ``parser``, the server's
    ``server.cli``."""
    MCP.add_arguments(parser)


def create(server, internal=None):
    """The MCP of ``server``, created on first access to ``server.mcp``.
    ``internal`` is the parent server's, for a child server's."""
    return MCP(server, internal=internal)


def bind(server, wslink_server):
    """Called once the web server is bound: settle ``server.mcp``, if it exists,
    then mount the MCP endpoint if agents in other processes may ever connect in
    this run, since routes freeze at start. Whether or not it serves http now:
    what ``mcp.mutable`` names may still turn it on."""
    _server_bound(server, False)
    mcp = server._mcp
    if mcp is not None:
        mcp._start()
        serves = mcp._may_serve_http()
    else:
        serves = may_serve_http_at_start(server.server_options)
    if serves:
        from trame_mcp.endpoint.aiohttp import mount  # noqa: PLC0415

        _server_bound(server, mount(server, wslink_server))


def ready(server):
    """Called when the server is ready: announce agent access when it is live."""
    mcp = server._mcp
    if mcp is not None:
        mcp._on_ready()
        if mcp._exposes_anything():
            return
    if cli.to_launch_options(server.server_options).enabled:
        logger.warning("--mcp is given, but this app exposes nothing to agents")
