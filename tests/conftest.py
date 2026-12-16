"""What the tests share."""

import pytest_asyncio


@pytest_asyncio.fixture
async def run_server():
    """Start a trame server as an application does (``exec_mode="task"``, on a
    free port) and wait until it is ready: ``await run_server(server)``. Every
    server it started is stopped once the test ends."""
    running = []

    async def run(server, **kwargs):
        server.start(
            exec_mode="task",
            port=0,
            open_browser=False,
            show_connection_info=False,
            disable_logging=True,
            **kwargs,
        )
        await server.ready
        running.append(server)
        return server

    yield run
    for server in reversed(running):
        await server.stop()
