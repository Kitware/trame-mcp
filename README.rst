trame-mcp: agent access to trame applications
===========================================================================

.. image:: https://github.com/Kitware/trame-mcp/actions/workflows/test_and_release.yml/badge.svg
    :target: https://github.com/Kitware/trame-mcp/actions/workflows/test_and_release.yml
    :alt: Test and Release

trame-mcp lets agents use a running `trame <https://kitware.github.io/trame/>`_
application through MCP (Model Context Protocol), the protocol coding agents
such as Claude Code and Codex use to call tools. Agents in other processes
connect over HTTP, on the application's own port. Agents inside the process,
such as an assistant built into the application, use ``server.mcp.client()``.

Agents get what the application declares: its own tools, resources and
prompts, the state keys it exposes, and the components and models whose classes
mark what agents may read, change and call.


Installing
-----------------------------------------------------------

trame-mcp is an optional part of trame:

.. code-block:: bash

    pip install "trame[mcp]"

``trame-server[mcp]`` and ``pip install trame-mcp`` install the same thing.

Installing it turns nothing on. Agent access stays off until the application
turns it on, or the person running it launches it with ``--mcp``. Without
trame-mcp, a trame server has no ``server.mcp``, and refuses to start when asked
for agent access.


Usage
-----------------------------------------------------------

.. code-block:: python

    from trame.app import get_server

    server = get_server()
    server.state.resolution = 6

    # Agents read and write it as a property of the "state" object
    server.state.mcp_expose("resolution", type=int, description="Facets of the cone")


    @server.mcp.tool
    def reset_resolution() -> str:
        """Reset the resolution to its default value (6)."""
        server.state.resolution = 6
        return "Resolution reset to 6"

.. code-block:: bash

    python app.py --mcp

The console prints the commands that start a Claude Code or Codex session
connected to the application.

The **Agents (MCP)** guide of the `trame documentation
<https://kitware.github.io/trame/>`_ covers what applications write, and
``python app.py --help`` lists the launch flags (``--mcp``,
``--mcp-permission-deny``, ...).


How it fits in trame
-----------------------------------------------------------

* **trame-common** holds what classes declare, and knows nothing about
  serving: the decorators (``from trame.decorators import mcp``) and
  ``MCPExposable``. A class can declare what agents use whether or not
  trame-mcp is installed.
* **trame-server** creates ``server.mcp`` with trame-mcp when it is
  installed, through ``trame_mcp.hooks``, and tells it when the server binds
  its port and is ready.
* **trame-mcp** is the MCP server: the protocol, the HTTP endpoint, the
  objects agents reach, and the permissions.

``src/trame_mcp/README.md`` explains how it works, for the people and coding
agents who change it.


License
-----------------------------------------------------------

trame-mcp is made available under the Apache License, Version 2.0. For more
details, see `LICENSE <https://github.com/Kitware/trame-mcp/blob/main/LICENSE>`_.


Community
-----------------------------------------------------------

`Trame <https://kitware.github.io/trame/>`_ | `Discussions <https://github.com/Kitware/trame/discussions>`_ | `Issues <https://github.com/Kitware/trame/issues>`_ | `Contact Us <https://www.kitware.com/contact-us/>`_


Development
-----------------------------------------------------------

.. code-block:: bash

    # Create a venv and install the package with its development dependencies
    python -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"

    # Run the tests
    pytest

    # Install the commit checks, and run them
    pre-commit install
    pre-commit run --all-files
