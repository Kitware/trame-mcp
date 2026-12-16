"""The HTTP endpoint (``server.mcp.http``): the web-server-agnostic handler
with fake requests, then end to end on a real trame server."""

import asyncio
import base64
import itertools
import json
import logging
import re
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from trame.app import get_server
from trame_common.decorators import mcp as mcp_decorators
from trame_common.obj.component import TrameComponent
from trame_server.client import WsLinkSession
from trame_server.protocol import CoreServer

from trame_mcp import Progress
from trame_mcp.core import endpoint_mounted
from trame_mcp.endpoint import (
    SHELLS,
    HTTPRequest,
    MCPEndpoint,
    claude_command,
    codex_command,
    core,
    is_loopback,
)
from trame_mcp.endpoint.aiohttp import mount, routes
from trame_mcp.protocol import (
    HEADER_MISMATCH,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    REQUEST_CANCELLED,
    UNSUPPORTED_VERSION,
)

LAUNCH_VARIABLES = ("TRAME_ARGS",)
DISABLED = "Agent access (MCP) is off"
SECRET = "s3cret"

_counter = itertools.count()


def rpc(method, params=None, rpc_id=1):
    msg = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def modern(method, params=None, rpc_id=1, version="2026-07-28"):
    """A request as clients of 2026-07-28 send it: its version and the
    client's capabilities in _meta."""
    meta = {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return rpc(method, {**(params or {}), "_meta": meta}, rpc_id=rpc_id)


def mirrored(message):
    """The headers a 2026-07-28 client sends with ``message``."""
    params = message["params"]
    headers = {
        "MCP-Protocol-Version": params["_meta"][
            "io.modelcontextprotocol/protocolVersion"
        ],
        "Mcp-Method": message["method"],
    }
    field = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
    if message["method"] in field:
        headers["Mcp-Name"] = params[field[message["method"]]]
    return headers


def new_server():
    return get_server(f"test_mcp_endpoint_{next(_counter)}")


@pytest.fixture(autouse=True)
def _no_launch_options(monkeypatch):
    for name in LAUNCH_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # Launched with agent access on, which the tests may switch once running
    monkeypatch.setenv("TRAME_ARGS", "--mcp --mcp-mutable activate")


# -----------------------------------------------------------------------------
# The handler, with fake requests
# -----------------------------------------------------------------------------


def request(
    message=None,
    *,
    headers=None,
    authorization=f"Bearer {SECRET}",
    authority="localhost:8080",
    content_type="application/json",
    disconnected=lambda: False,
):
    """A request as a web server adapter hands it to the endpoint, carrying the
    key of the ``mcp`` fixture unless ``authorization`` says otherwise."""
    if isinstance(message, bytes):
        body = message
    else:
        body = json.dumps(rpc("ping") if message is None else message).encode()
    all_headers = {"content-type": content_type} if content_type else {}
    if authorization:
        all_headers["authorization"] = authorization
    all_headers.update({k.lower(): v for k, v in (headers or {}).items()})

    async def read():
        return body

    return HTTPRequest(
        method="POST",
        headers=all_headers,
        authority=authority,
        read=read,
        disconnected=disconnected,
    )


@pytest.fixture
def mcp():
    mcp = new_server().mcp
    mcp.enabled = True
    mcp.http.secret = SECRET
    return mcp


@pytest.fixture
def handler(mcp):
    return MCPEndpoint(mcp.server)


def test_is_loopback():
    for host in (
        "localhost",
        "LOCALHOST",
        "app.localhost",
        "127.0.0.1",
        "127.8.0.1",
        "::1",
        "[::1]",
    ):
        assert is_loopback(host), host
    for host in (
        None,
        "",
        "0.0.0.0",
        "::",
        "192.168.1.5",
        "example.com",
        "localhost.evil.com",
    ):
        assert not is_loopback(host), host


def test_the_url_before_start():
    server = new_server()
    assert server.server_options is None
    assert server.mcp.http.url == "http://localhost:0/mcp"


def test_the_url_is_https_with_ssl():
    server = new_server()
    # wslink replaces "adhoc" with the generated (cert, key) files at start
    for ssl in ("adhoc", ("cert.pem", "key.pem")):
        server._server_options = SimpleNamespace(host="localhost", ssl=ssl)
        assert server.mcp.http.url == "https://localhost:0/mcp"
    server._server_options = SimpleNamespace(host="localhost", ssl="")
    assert server.mcp.http.url == "http://localhost:0/mcp"


@pytest.mark.asyncio
async def test_before_server_mcp_exists_it_answers_503():
    server = new_server()
    child = server.create_child_server(prefix="child_")
    for handler in (MCPEndpoint(server), MCPEndpoint(child)):
        response = await handler.post(request())
        assert response.status == 503
        assert response.body == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32000, "message": DISABLED},
        }
    assert server._mcp is None  # a request does not create it


@pytest.mark.asyncio
async def test_a_request_reaches_the_protocol(handler):
    response = await handler.post(request(rpc("ping", rpc_id=4)))
    assert response.status == 200
    assert response.body == {"jsonrpc": "2.0", "id": 4, "result": {}}
    assert response.headers == {}

    # an invalid JSON-RPC message is refused, and why is in the body
    response = await handler.post(request({"jsonrpc": "1.0", "id": 1}))
    assert response.status == 400
    assert response.body["error"]["code"] == INVALID_REQUEST


@pytest.mark.asyncio
async def test_initialize_gives_each_client_a_session(handler):
    first = await handler.post(request(rpc("initialize", {})))
    second = await handler.post(request(rpc("initialize", {})))
    assert first.status == second.status == 200
    session = first.headers["Mcp-Session-Id"]
    assert len(session) >= 24
    assert second.headers["Mcp-Session-Id"] != session


@pytest.mark.asyncio
async def test_notifications_are_acknowledged_without_a_body(handler):
    notification = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    response = await handler.post(request(notification))
    assert (response.status, response.body) == (202, None)
    response = await handler.post(request({"jsonrpc": "2.0", "id": 9, "result": {}}))
    assert response.status == 202
    response = await handler.post(request({"jsonrpc": "2.0", "id": 9, "error": {}}))
    assert response.status == 202


@pytest.mark.asyncio
async def test_a_request_without_a_method_is_refused(handler):
    """Neither a request nor a response: the client would wait for nothing."""
    response = await handler.post(request({"jsonrpc": "2.0", "id": 3, "params": {}}))
    assert response.status == 400
    assert response.body == {
        "jsonrpc": "2.0",
        "id": 3,
        "error": {
            "code": INVALID_REQUEST,
            "message": "Invalid request: a request needs a method, and a response "
            "a result or an error",
        },
    }
    response = await handler.post(request({"jsonrpc": "2.0", "id": [3]}))
    assert (response.status, response.body["id"]) == (400, None)


@pytest.mark.asyncio
async def test_a_request_without_an_id_is_refused(handler, mcp):
    calls = []

    @mcp.tool
    def reset() -> str:
        calls.append(1)
        return "reset"

    call = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "reset"}}
    for message in (call, {**call, "id": None}):
        # Headers that do not match: no check is skipped for want of an id
        response = await handler.post(request(message, headers={"Mcp-Method": "ping"}))
        assert response.status == 400
        assert response.body["error"]["code"] == INVALID_REQUEST
    assert calls == []


@pytest.mark.asyncio
async def test_bodies_it_does_not_take(handler):
    for body in (b"{not json", b"\xff\xfe"):
        response = await handler.post(request(body))
        assert response.status == 400
        assert response.body["error"] == {"code": -32700, "message": "Parse error"}
    response = await handler.post(request([rpc("ping")]))
    assert response.status == 400
    assert response.body["error"] == {
        "code": -32600,
        "message": "JSON-RPC batching is not supported",
    }


def test_get_and_delete_are_not_supported():
    response = MCPEndpoint.unsupported()
    assert (response.status, response.body) == (405, None)
    assert response.headers == {"Allow": "POST"}


@pytest.mark.asyncio
async def test_the_checks_run_in_order(handler, mcp, run_server):
    evil = {"Origin": "https://evil.example"}

    # 1. Origin, before anything else
    await run_server(
        mcp.server
    )  # running, so that --mcp-mutable activate lets it switch
    mcp.enabled = False
    response = await handler.post(
        request(headers=evil, authorization=None, content_type="text/plain")
    )
    assert response.status == 403
    assert response.body["error"]["message"] == "Origin not allowed"

    # 2. the key
    response = await handler.post(request(authorization=None, content_type=None))
    assert response.status == 401
    assert response.headers == {"WWW-Authenticate": "Bearer"}

    # 3. enabled
    response = await handler.post(request(content_type="text/plain"))
    assert response.status == 503

    # 4. the content type
    mcp.enabled = True
    for content_type in ("text/plain", None, "application/jsonx"):
        response = await handler.post(request(content_type=content_type))
        assert response.status == 415, content_type
    response = await handler.post(
        request(content_type="Application/JSON; charset=utf-8")
    )
    assert response.status == 200


@pytest.mark.asyncio
async def test_origins(handler, mcp):
    async def status(origin, **kwargs):
        response = await handler.post(request(headers={"Origin": origin}, **kwargs))
        return response.status

    assert await status("https://evil.example") == 403
    assert await status("null") == 403  # sandboxed frames, file://
    assert await status("not a url") == 403
    # Local browser tools (e.g. MCP Inspector)
    assert await status("http://localhost:6274") == 200
    assert await status("http://127.0.0.1:6274") == 200
    assert await status("http://[::1]:6274") == 200

    # Listed origins
    mcp.http.allowed_origins = "https://trusted.example/"
    assert mcp.http.allowed_origins == ("https://trusted.example",)
    assert await status("https://trusted.example") == 200
    assert await status("https://other.example") == 403

    # The page served next to the endpoint (its own origin)
    async def from_page(origin):
        response = await handler.post(
            request(headers={"Origin": origin}, authority="app.example:8443")
        )
        return response.status

    assert await from_page("https://app.example:8443") == 200
    assert await from_page("https://app.example:9999") == 403

    async def from_host(origin, authority):
        response = await handler.post(
            request(headers={"Origin": origin}, authority=authority)
        )
        return response.status

    assert await from_host("https://app.example:8443", "App.Example:8443") == 200


@pytest.mark.asyncio
async def test_allowed_origins_compare_as_browsers_send_them(handler, mcp):
    async def status(origin):
        response = await handler.post(request(headers={"Origin": origin}))
        return response.status

    mcp.http.allowed_origins = [
        "https://MyHost.example:443/",
        "HTTP://Other.example:8080",
        "vscode-webview://Panel",
    ]
    assert mcp.http.allowed_origins == (
        "https://myhost.example",
        "http://other.example:8080",
        "vscode-webview://panel",
    )
    assert await status("https://myhost.example") == 200
    assert await status("https://MyHost.example") == 200
    assert await status("http://other.example:8080") == 200
    assert await status("vscode-webview://panel") == 200
    assert await status("http://other.example") == 403

    for wrong in ("https://myhost.example/app", "null", "myhost.example", "https://"):
        with pytest.raises(ValueError, match="Not an origin"):
            mcp.http.allowed_origins = [wrong]
    assert mcp.http.allowed_origins[0] == "https://myhost.example"  # unchanged


@pytest.mark.asyncio
async def test_the_key(handler, mcp):
    async def status(authorization=None, **kwargs):
        response = await handler.post(request(authorization=authorization, **kwargs))
        return response.status

    assert await status() == 401
    assert await status("Bearer nope") == 401
    assert await status("Bearer ") == 401
    assert await status("Basic s3cret") == 401
    assert await status("Bearer s3cret") == 200
    assert await status("bearer  s3cret ") == 200
    # the key is the check, whatever the host name, loopback or not
    assert await status(authority="localhost:8080") == 401
    assert await status("Bearer s3cret", authority="myhost.lan:8080") == 200

    # without a key (before start, when one is generated), nothing gets in
    mcp.http.secret = None
    assert mcp.http.secret is None
    assert await status() == 401
    assert await status("Bearer ") == 401


@pytest.mark.asyncio
async def test_a_client_that_disconnects_cancels_its_call(handler, mcp, monkeypatch):
    monkeypatch.setattr(core, "DISCONNECT_POLL", 0.01)
    started, cleaned_up = asyncio.Event(), asyncio.Event()
    gone = False

    @mcp.tool
    async def wait_forever() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()
        return "done"

    @mcp.tool
    def quick() -> str:
        return "quick"

    posting = asyncio.ensure_future(
        handler.post(
            request(
                rpc("tools/call", {"name": "wait_forever"}),
                disconnected=lambda: gone,
            )
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    gone = True
    response = await asyncio.wait_for(posting, 1)
    assert (response.status, response.body) == (499, None)
    assert response.reason == "Client Closed Request"
    assert cleaned_up.is_set()

    # The tool lock was released: the next call runs
    response = await asyncio.wait_for(
        handler.post(request(rpc("tools/call", {"name": "quick"}))), 1
    )
    assert response.body["result"]["content"][0]["text"] == "quick"


@pytest.mark.asyncio
async def test_a_client_gone_before_its_streamed_response(handler, mcp, caplog):
    @mcp.tool
    async def crunch(progress: Progress | None = None) -> str:
        await progress(1, total=1)
        return "crunched"

    written = []

    async def open_stream(_headers):
        async def write(text):
            if '"result"' in text:  # the client left once the tool was done
                msg = "Cannot write to closing transport"
                raise ConnectionResetError(msg)
            written.append(text)

        return write

    message = rpc("tools/call", {"name": "crunch", "_meta": {"progressToken": "t"}})
    sent = request(message, headers={"Accept": "application/json, text/event-stream"})
    sent.open_stream = open_stream
    with caplog.at_level(logging.INFO, logger="trame_mcp.endpoint.core"):
        response = await handler.post(sent)

    assert (response.status, response.streamed) == (499, True)
    assert [json.loads(text.split("data: ")[1])["method"] for text in written] == [
        "notifications/progress"
    ]
    (record,) = [r for r in caplog.records if "disconnected" in r.message]
    assert record.levelno == logging.INFO


@pytest.mark.asyncio
async def test_a_session_scopes_cancellation(handler, mcp):
    started = asyncio.Event()

    @mcp.tool
    async def long_job() -> str:
        started.set()
        await asyncio.Event().wait()
        return "done"

    session = {"Mcp-Session-Id": "abc"}
    posting = asyncio.ensure_future(
        handler.post(
            request(rpc("tools/call", {"name": "long_job"}, rpc_id=3), headers=session)
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    cancel = {
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": 3},
    }
    response = await handler.post(request(cancel, headers={"Mcp-Session-Id": "xyz"}))
    assert response.status == 202
    await asyncio.sleep(0.01)
    assert not posting.done()
    await handler.post(request(cancel, headers=session))
    response = await asyncio.wait_for(posting, 1)
    assert response.status == 200
    assert response.body["error"]["code"] == REQUEST_CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", ["2026-07-28", "without a session"])
async def test_clients_without_a_session_never_cancel_each_others_calls(
    handler, mcp, revision
):
    """Two agents use the same request id. Without a session, a notification
    reaches no request (2026-07-28 clients cancel by closing it), so neither
    can cancel the other's call."""
    release = asyncio.Event()
    started = []

    @mcp.tool(concurrent=True)
    async def long_job(who: str) -> str:
        started.append(who)
        await release.wait()
        return who

    def call(who):
        params = {"name": "long_job", "arguments": {"who": who}}
        if revision == "2026-07-28":
            message = modern("tools/call", params, rpc_id=1)
            return handler.post(request(message, headers=mirrored(message)))
        return handler.post(request(rpc("tools/call", params, rpc_id=1)))

    first = asyncio.ensure_future(call("a"))
    second = asyncio.ensure_future(call("b"))
    while len(started) < 2:
        await asyncio.sleep(0.005)

    cancel = {
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": 1},
    }
    assert (await handler.post(request(cancel))).status == 202
    await asyncio.sleep(0.01)
    assert not first.done()
    assert not second.done()

    release.set()
    responses = await asyncio.wait_for(asyncio.gather(first, second), 1)
    assert [r.body["result"]["content"][0]["text"] for r in responses] == ["a", "b"]


def test_aiohttp_routes():
    served = routes(MCPEndpoint(new_server()), "/api/mcp")
    assert [(r.method, r.path) for r in served] == [
        ("POST", "/api/mcp"),
        ("GET", "/api/mcp"),
        ("DELETE", "/api/mcp"),
    ]


def test_mount_needs_an_aiohttp_application(caplog):
    server = new_server()
    advice = "Agents in the process can use server.mcp.client()"
    with caplog.at_level(logging.INFO, logger="trame_mcp"):
        assert mount(server, SimpleNamespace(app=object())) is False
        # only worth mentioning to an app that uses agents
        assert advice not in caplog.text
        server.mcp  # noqa: B018
        assert mount(server, SimpleNamespace()) is False
    assert advice in caplog.text


def test_the_claude_command_adds_the_server_for_one_session():
    assert claude_command("app", "http://localhost:8080/mcp") == (
        "claude --mcp-config "
        """'{"mcpServers":{"app":{"type":"http","url":"http://localhost:8080/mcp"}}}'"""
    )
    assert claude_command("app", "http://h:8080/mcp", "s3cret").endswith(
        """"headers":{"Authorization":"Bearer s3cret"}}}}'"""
    )
    # The JSON stays one shell word whatever the name holds
    assert shlex.split(claude_command("it's", "http://h/mcp"))[-1] == (
        """{"mcpServers":{"it's":{"type":"http","url":"http://h/mcp"}}}"""
    )


def test_the_codex_command_adds_the_server_for_one_session():
    """Codex takes a value that isn't TOML as a string: no quotes of its own,
    so one command for every shell."""
    assert codex_command("app", "http://localhost:8080/mcp") == (
        'codex -c "mcp_servers.app.url=http://localhost:8080/mcp"'
    )
    for shell in SHELLS:
        assert codex_command("app", "http://h:8080/mcp", "s3cret", shell) == (
            'codex -c "mcp_servers.app.url=http://h:8080/mcp" '
            '-c "mcp_servers.app.http_headers.Authorization=Bearer s3cret"'
        )
    # A key shells would change: quoted for bash and zsh only
    assert shlex.split(codex_command("app", "http://h/mcp", 'a$b"c'))[-1] == (
        'mcp_servers.app.http_headers.Authorization=Bearer a$b"c'
    )
    with pytest.raises(ValueError, match="A cmd command cannot hold"):
        codex_command("app", "http://h/mcp", "a%b", "cmd")


def test_the_claude_command_for_windows_shells():
    config = (
        '{"mcpServers":{"app":{"type":"http","url":"http://h/mcp",'
        '"headers":{"Authorization":"Bearer s3cret"}}}}'
    )
    quoted = '"' + config.replace('"', '\\"') + '"'
    assert claude_command("app", "http://h/mcp", "s3cret", "cmd") == (
        f"claude --mcp-config {quoted}"
    )
    # PowerShell runs the cmd one: it passes a string to cmd as it is, in 5.1
    # and 7, whatever program it is for
    assert claude_command("app", "http://h/mcp", "s3cret", "powershell") == (
        f"cmd /c 'claude --mcp-config {quoted}'"
    )
    # Characters these shells change are refused, not quoted wrong
    for key in ("a%b", 'a"b', "a&b", "a|b", "a^b", "a<b>", "a!b", "a\\b"):
        for shell in ("cmd", "powershell"):
            with pytest.raises(ValueError, match=f"A {shell} command cannot hold"):
                claude_command("app", "http://h/mcp", key, shell)
    with pytest.raises(ValueError, match="shell is one of posix, cmd, powershell"):
        claude_command("app", "http://h/mcp", shell="fish")


# A name, URL and key using every plain character
PLAIN_URL = "http://[::1]:8080/mcp"
PLAIN_KEY = "k3Y ._:/@[]+=,~-"


POSIX_SHELLS = ("sh", "bash", "zsh")
WINDOWS_SHELLS = ("cmd", "powershell", "pwsh")


def _arguments_through(shell, command, tmp_path):
    """The arguments ``command`` gives its program, run in ``shell`` as a user
    would paste it: a stand-in program in place of claude or codex prints
    them."""
    script = tmp_path / "arguments.py"
    script.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    if shell in WINDOWS_SHELLS:
        stand_in = f'"{sys.executable}" "{script}"'
    else:
        stand_in = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
    # The program, wherever the command runs it (PowerShell's through cmd)
    pasted = re.sub(r"\b(claude|codex)\b", lambda _: stand_in, command, count=1)
    if shell == "cmd":
        # /s: what follows /c is run as it is, its outer quotes removed
        run = f'cmd /d /s /c "{pasted}"'
    elif shell in WINDOWS_SHELLS:
        if pasted.startswith('"'):  # a quoted program is run with &
            pasted = f"& {pasted}"
        ps1 = tmp_path / "pasted.ps1"
        ps1.write_text(f"{pasted}\n")
        run = [shell, "-NoProfile", "-NonInteractive"]
        run += ["-ExecutionPolicy", "Bypass", "-File", str(ps1)]
    else:
        run = [shell, "-c", pasted]
    done = subprocess.run(run, capture_output=True, text=True, check=True, timeout=60)
    return json.loads(done.stdout)


@pytest.mark.parametrize("shell", POSIX_SHELLS + WINDOWS_SHELLS)
def test_the_commands_work_in_their_shells(shell, tmp_path):
    """Each command, pasted in the shell it is printed for, gives Claude Code
    and Codex the server's name, URL and key unchanged."""
    windows = shell in WINDOWS_SHELLS
    if windows != (sys.platform == "win32") or shutil.which(shell) is None:
        pytest.skip(f"no {shell} here")
    flavor = "posix" if not windows else "cmd" if shell == "cmd" else "powershell"

    claude = claude_command("app", PLAIN_URL, PLAIN_KEY, flavor)
    config = json.loads(_arguments_through(shell, claude, tmp_path)[1])
    assert config == {
        "mcpServers": {
            "app": {
                "type": "http",
                "url": PLAIN_URL,
                "headers": {"Authorization": f"Bearer {PLAIN_KEY}"},
            }
        }
    }
    codex = codex_command("app", PLAIN_URL, PLAIN_KEY, flavor)
    assert _arguments_through(shell, codex, tmp_path) == [
        "-c",
        f"mcp_servers.app.url={PLAIN_URL}",
        "-c",
        f"mcp_servers.app.http_headers.Authorization=Bearer {PLAIN_KEY}",
    ]
    if not windows:  # and any key, for bash and zsh
        key = "a'b\"c$d`e\\f!g%h&i|j"
        claude = claude_command("it's", PLAIN_URL, key)
        config = json.loads(_arguments_through(shell, claude, tmp_path)[1])
        assert (
            config["mcpServers"]["it's"]["headers"]["Authorization"] == f"Bearer {key}"
        )
        codex = codex_command("app", PLAIN_URL, key)
        arguments = _arguments_through(shell, codex, tmp_path)
        assert (
            arguments[-1] == f"mcp_servers.app.http_headers.Authorization=Bearer {key}"
        )


# -----------------------------------------------------------------------------
# End to end: a real trame server, MCP over HTTP
# -----------------------------------------------------------------------------


async def start(server, **kwargs):
    server.start(
        exec_mode="task",
        port=0,
        open_browser=False,
        show_connection_info=False,
        disable_logging=True,
        **kwargs,
    )
    await server.ready


async def post(session, server, message=None, path="/mcp", *, secret=True, **kwargs):
    """POST ``message`` to the running ``server``, with ``secret`` as the key:
    True for the server's own, None for no key."""
    url = f"http://localhost:{server.port}{path}"
    if "data" not in kwargs:
        kwargs.setdefault("json", message or rpc("ping"))
    if secret is True:
        secret = server._mcp.http.secret if server._mcp is not None else None
    if secret:
        kwargs["headers"] = {
            "Authorization": f"Bearer {secret}",
            **(kwargs.get("headers") or {}),
        }
    async with session.post(url, **kwargs) as resp:
        body = await resp.json(content_type=None) if resp.status != 202 else None
        return resp.status, body


def bearer(mcp):
    """The header carrying ``mcp``'s key."""
    return {"Authorization": f"Bearer {mcp.http.secret}"}


async def status_of(session, server, path="/mcp", method="POST"):
    url = f"http://localhost:{server.port}{path}"
    kwargs = {"json": rpc("ping")} if method == "POST" else {}
    async with session.request(method, url, **kwargs) as resp:
        return resp.status, resp.headers.get("Allow", "")


@pytest_asyncio.fixture
async def running_server():
    server = new_server()
    mcp = server.mcp
    mcp.enabled = True

    server.state.resolution = 6
    server.state.mcp_expose("resolution", type=int)

    @mcp.tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    await start(server)
    yield server, mcp
    await server.stop()


@pytest.mark.asyncio
async def test_an_agent_change_reaches_the_browser(running_server):
    """What an agent changes is pushed to the pages connected to the app, as a
    user's change is, without anything else flushing the state: through the
    state object, or the app's own tool, which assigns without `with state:`."""
    server, mcp = running_server

    @mcp.tool
    def set_resolution(resolution: int) -> int:
        server.state.resolution = resolution
        return resolution

    async def pushed_soon(change):
        for _ in range(100):
            if change in pushed:
                return True
            await asyncio.sleep(0.01)
        return False

    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"ws://localhost:{server.port}/ws") as ws,
    ):
        browser = WsLinkSession(ws)
        pushed = []
        browser.register_subscription("trame.state.topic", pushed.append)
        listening = asyncio.ensure_future(browser.listen())
        try:
            await (await browser.auth(secret=CoreServer.authentication_token))

            update = {"target": "state", "values": {"resolution": 24}}
            message = rpc("tools/call", {"name": "object_update", "arguments": update})
            status, body = await post(http, server, message)
            assert (status, body["result"].get("isError")) == (200, None)
            assert await pushed_soon({"resolution": 24})

            arguments = {"resolution": 32}
            message = rpc(
                "tools/call", {"name": "set_resolution", "arguments": arguments}
            )
            status, body = await post(http, server, message)
            assert (status, body["result"].get("isError")) == (200, None)
            assert await pushed_soon({"resolution": 32})
        finally:
            await browser.close()
            await listening


@pytest.mark.asyncio
async def test_http_roundtrip(running_server):
    server, mcp = running_server
    url = f"http://localhost:{server.port}/mcp"
    assert mcp.http.url == url

    async with aiohttp.ClientSession() as session:
        # initialize: the preferred version, or the client's when it is known
        status, body = await post(session, server, rpc("initialize", {}))
        assert status == 200
        assert body["result"]["protocolVersion"] == "2025-11-25"
        _, body = await post(
            session, server, rpc("initialize", {"protocolVersion": "2025-06-18"})
        )
        assert body["result"]["protocolVersion"] == "2025-06-18"

        # initialized notification -> 202, empty
        status, _ = await post(
            session, server, {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        assert status == 202

        # tools/list
        _, body = await post(session, server, rpc("tools/list"))
        assert {"add", "object_get", "object_update"} <= {
            t["name"] for t in body["result"]["tools"]
        }

        # tools/call -> touches real trame state
        update = {"target": "state", "values": {"resolution": 24}}
        _, body = await post(
            session,
            server,
            rpc("tools/call", {"name": "object_update", "arguments": update}),
        )
        assert body["result"].get("isError") is None
        assert server.state.resolution == 24

        # schema-checked: a string never reaches the state
        update = {"target": "state", "values": {"resolution": "x"}}
        _, body = await post(
            session,
            server,
            rpc("tools/call", {"name": "object_update", "arguments": update}),
        )
        assert body["result"]["isError"] is True
        assert server.state.resolution == 24

        # GET and DELETE are not supported (stateless server)
        assert await status_of(session, server, method="GET") == (405, "POST")
        assert await status_of(session, server, method="DELETE") == (405, "POST")

        # batch rejected
        status, _ = await post(session, server, [rpc("ping")])
        assert status == 400

        # malformed json
        status, _ = await post(
            session,
            server,
            data=b"{not json",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400


@pytest.mark.asyncio
async def test_cross_site_requests_are_rejected(running_server):
    server, mcp = running_server
    attack = rpc(
        "tools/call",
        {
            "name": "object_update",
            "arguments": {"target": "state", "values": {"resolution": 99}},
        },
    )

    async with aiohttp.ClientSession() as session:
        # A page on another site: browsers attach its Origin
        status, _ = await post(
            session, server, attack, headers={"Origin": "https://evil.example"}
        )
        assert status == 403
        status, _ = await post(session, server, attack, headers={"Origin": "null"})
        assert status == 403

        # "Simple" request a browser sends without CORS preflight
        status, _ = await post(
            session, server, data=b"{}", headers={"Content-Type": "text/plain"}
        )
        assert status == 415

        # DNS rebinding: attacker domain resolved to 127.0.0.1, same-origin to
        # the browser, but the page doesn't know the key
        rebound = f"evil.example:{server.port}"
        status, _ = await post(
            session,
            server,
            attack,
            secret=None,
            headers={"Host": rebound, "Origin": f"http://{rebound}"},
        )
        assert status == 401

        assert server.state.resolution == 6

        # Local browser tools (e.g. MCP Inspector) and listed origins are fine
        status, _ = await post(
            session, server, headers={"Origin": "http://localhost:6274"}
        )
        assert status == 200
        mcp.http.allowed_origins = ["https://trusted.example/"]
        status, _ = await post(
            session, server, headers={"Origin": "https://trusted.example"}
        )
        assert status == 200


@pytest.mark.asyncio
async def test_a_2026_client(running_server):
    """No handshake and no session: each request names its version."""
    server, _ = running_server
    url = f"http://localhost:{server.port}/mcp"
    call = modern("tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}})
    async with aiohttp.ClientSession(headers=bearer(server.mcp)) as session:
        async with session.post(url, json=call, headers=mirrored(call)) as resp:
            assert resp.status == 200
            assert "Mcp-Session-Id" not in resp.headers
            body = await resp.json()
        assert body["result"]["content"] == [{"type": "text", "text": "5"}]
        assert body["result"]["resultType"] == "complete"

        discover = modern("server/discover")
        status, body = await post(session, server, discover, headers=mirrored(discover))
        assert status == 200
        assert body["result"]["supportedVersions"][0] == "2026-07-28"


@pytest.mark.asyncio
async def test_a_2026_request_mirrors_its_body_in_headers(running_server):
    server, _ = running_server
    call = modern("tools/call", {"name": "add", "arguments": {"a": 1}})
    good = mirrored(call)

    async def send(headers, message=call):
        async with aiohttp.ClientSession() as session:
            return await post(session, server, message, headers=headers)

    for missing in good:
        status, body = await send({k: v for k, v in good.items() if k != missing})
        assert status == 400
        assert body["id"] == 1
        assert body["error"]["code"] == HEADER_MISMATCH
        assert f"the {missing} header is missing" in body["error"]["message"]

    for header in ("Mcp-Name", "Mcp-Method", "MCP-Protocol-Version"):
        status, body = await send({**good, header: "other"})
        assert status == 400
        assert "does not match body value" in body["error"]["message"]

    # A name outside plain ASCII is sent in the Base64 form
    encoded = "=?base64?" + base64.b64encode(b"add").decode() + "?="
    assert (await send({**good, "Mcp-Name": encoded}))[0] == 200
    assert (await send({**good, "Mcp-Name": "=?base64?not base64?="}))[0] == 400

    # Headers of 2026-07-28 on a body that doesn't name its version
    status, body = await send(
        {"MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/list"},
        message=rpc("tools/list"),
    )
    assert (status, body["error"]["code"]) == (400, HEADER_MISMATCH)


@pytest.mark.asyncio
async def test_a_2026_request_the_server_cannot_serve(running_server):
    server, _ = running_server

    async def send(message):
        async with aiohttp.ClientSession() as session:
            return await post(session, server, message, headers=mirrored(message))

    status, body = await send(modern("tools/list", version="2099-01-01"))
    assert (status, body["error"]["code"]) == (400, UNSUPPORTED_VERSION)
    assert body["error"]["data"]["requested"] == "2099-01-01"

    message = modern("tools/list")
    del message["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
    status, body = await send(message)
    assert (status, body["error"]["code"]) == (400, INVALID_PARAMS)

    for method in ("ping", "initialize", "subscriptions/listen"):
        status, body = await send(modern(method))
        assert (status, body["id"], body["error"]["code"]) == (404, 1, METHOD_NOT_FOUND)


@pytest.mark.asyncio
async def test_key_auth(running_server):
    server, mcp = running_server
    generated = mcp.http.secret  # the server listens on loopback: still a key

    async with aiohttp.ClientSession() as session:
        url = f"http://localhost:{server.port}/mcp"
        async with session.post(url, json=rpc("ping")) as resp:
            assert resp.status == 401
            assert resp.headers["WWW-Authenticate"] == "Bearer"
        status, _ = await post(session, server, secret="nope")
        assert status == 401
        status, _ = await post(
            session,
            server,
            secret=None,
            headers={"Authorization": f"bearer {generated}"},
        )
        assert status == 200
        # e.g. through a reverse proxy
        status, _ = await post(
            session, server, headers={"Host": f"myhost.lan:{server.port}"}
        )
        assert status == 200

        # the key can't change once the server runs
        mcp.http.secret = "s3cret"
        status, _ = await post(session, server, secret=generated)
        assert status == 200


@pytest.mark.asyncio
async def test_runtime_enable_switch(running_server):
    server, mcp = running_server

    async with aiohttp.ClientSession() as session:
        mcp.enabled = False
        status, body = await post(session, server)
        assert status == 503
        assert body == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32000, "message": DISABLED},
        }

        mcp.enabled = True
        status, _ = await post(session, server)
        assert status == 200


@pytest.mark.asyncio
async def test_path_is_fixed_once_started(running_server):
    _, mcp = running_server
    with pytest.raises(RuntimeError, match="started"):
        mcp.http.path = "/other"
    assert mcp.http.path == "/mcp"


@pytest.mark.asyncio
async def test_initialize_gives_a_session_that_scopes_cancellation(running_server):
    server, mcp = running_server
    url = f"http://localhost:{server.port}/mcp"
    started, cleaned_up = asyncio.Event(), asyncio.Event()

    @mcp.tool
    async def long_job() -> str:
        started.set()
        try:
            await asyncio.Event().wait()  # until cancelled
        finally:
            cleaned_up.set()
        return "done"

    async with aiohttp.ClientSession(headers=bearer(mcp)) as session:
        async with session.post(url, json=rpc("initialize", {})) as resp:
            session_id = resp.headers["Mcp-Session-Id"]
        async with session.post(url, json=rpc("initialize", {})) as resp:
            assert resp.headers["Mcp-Session-Id"] != session_id  # one per client
        # other responses carry none
        async with session.post(url, json=rpc("ping")) as resp:
            assert "Mcp-Session-Id" not in resp.headers

        headers = {"Mcp-Session-Id": session_id}
        job = asyncio.ensure_future(
            post(
                session,
                server,
                rpc("tools/call", {"name": "long_job"}, rpc_id=3),
                headers=headers,
            )
        )
        await asyncio.wait_for(started.wait(), 2)

        cancel = {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 3, "reason": "timed out"},
        }
        # Another session's cancel leaves it running
        status, _ = await post(
            session, server, cancel, headers={"Mcp-Session-Id": "other"}
        )
        assert status == 202
        await asyncio.sleep(0.05)
        assert not job.done()

        status, _ = await post(session, server, cancel, headers=headers)
        assert status == 202
        status, body = await asyncio.wait_for(job, 2)
        assert status == 200
        assert body["id"] == 3
        assert body["error"] == {
            "code": REQUEST_CANCELLED,
            "message": "Request cancelled: timed out",
        }
        assert cleaned_up.is_set()


@pytest.mark.asyncio
async def test_a_client_that_disconnects_over_http_cancels_its_call(
    running_server, monkeypatch
):
    monkeypatch.setattr(core, "DISCONNECT_POLL", 0.02)
    server, mcp = running_server
    url = f"http://localhost:{server.port}/mcp"
    started, cleaned_up = asyncio.Event(), asyncio.Event()

    @mcp.tool
    async def wait_forever() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()
        return "done"

    async with aiohttp.ClientSession(headers=bearer(mcp)) as session:
        # A client giving up: its request times out and the connection closes
        with pytest.raises(asyncio.TimeoutError):
            await session.post(
                url,
                json=rpc("tools/call", {"name": "wait_forever"}),
                timeout=aiohttp.ClientTimeout(total=0.3),
            )
        assert started.is_set()
        await asyncio.wait_for(cleaned_up.wait(), 2)

        # The tool lock was released: the next call runs
        status, body = await post(
            session,
            server,
            rpc("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}),
        )
        assert status == 200
        assert body["result"]["content"][0]["text"] == "3"


# -----------------------------------------------------------------------------
# The route at start, and the banner
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_route_exists_before_server_mcp_does(monkeypatch, capsys):
    """Unless the launch keeps agents out for the whole run, the route is
    mounted at start; it answers 503 until the app creates server.mcp and,
    with --mcp-mutable activate, turns it on."""
    monkeypatch.setenv("TRAME_ARGS", "--mcp-mutable activate")
    server = new_server()
    await start(server)
    try:
        assert server._mcp is None
        assert endpoint_mounted(server) is True
        async with aiohttp.ClientSession() as session:
            status, body = await post(session, server)
            assert status == 503
            assert body["error"]["message"] == DISABLED
            assert server._mcp is None

            mcp = server.mcp  # created once the server runs
            assert mcp.http.url == f"http://localhost:{server.port}/mcp"
            with pytest.raises(RuntimeError, match="started"):
                mcp.http.path = "/other"
            status, _ = await post(session, server)
            assert status == 503
            assert "MCP server available" not in capsys.readouterr().out

            mcp.enabled = True
            assert f"MCP server available at {mcp.http.url}" in capsys.readouterr().out
            status, body = await post(session, server)
            assert (status, body["result"]) == (200, {})
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_server_mcp_created_once_running_with_mcp(capsys):
    """With --mcp, a server.mcp created once the server runs is announced as
    it is created, once."""
    server = new_server()
    await start(server)
    try:
        assert "MCP server available" not in capsys.readouterr().out
        mcp = server.mcp
        assert server.mcp is mcp
        assert capsys.readouterr().out.count("MCP server available") == 1
        async with aiohttp.ClientSession() as session:
            assert (await post(session, server))[0] == 200
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_off_until_enabled_then_announced(monkeypatch, capsys, caplog):
    """Declared but off: 503 and no banner; once running, the switch applies
    and the banner prints when access goes live, once."""
    monkeypatch.setenv("TRAME_ARGS", "--mcp-mutable activate")
    server = new_server()
    mcp = server.mcp

    @mcp.tool
    def hello() -> str:
        """Say hi."""
        return "hi"

    with caplog.at_level(logging.INFO, logger="trame_mcp"):
        await start(server)
    try:
        assert f"{mcp.http.url} is mounted, but agent access is off" in caplog.text
        assert mcp.enabled is False
        assert "MCP server available" not in capsys.readouterr().out
        async with aiohttp.ClientSession() as session:
            status, _ = await post(session, server)
            assert status == 503

            mcp.enabled = True
            out = capsys.readouterr().out
            assert f"MCP server available at {mcp.http.url}" in out
            name, url, secret = mcp.name, mcp.http.url, mcp.http.secret
            for label, command in (
                ("Claude Code, bash or zsh", claude_command(name, url, secret)),
                ("Claude Code, cmd", claude_command(name, url, secret, "cmd")),
                (
                    "Claude Code, PowerShell",
                    claude_command(name, url, secret, "powershell"),
                ),
                ("Codex, any shell", codex_command(name, url, secret)),
            ):
                assert f"  {label}:\n    {command}\n" in out
            status, _ = await post(session, server)
            assert status == 200

            mcp.enabled = False
            mcp.enabled = True
            assert "MCP server available" not in capsys.readouterr().out  # once
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_restart_keeps_what_changed_and_announces_again(monkeypatch, capsys):
    """Stopped and started again, as in Jupyter, the server keeps what the
    application changed while it ran, as it keeps the state, and announces
    agent access at its new address."""
    monkeypatch.setenv(
        "TRAME_ARGS", "--mcp-mutable activate,permission-allow,permission-deny"
    )
    server = new_server()
    mcp = server.mcp
    mcp.permissions.declare("files", "Read files", allowed=False)

    @mcp.tool(requires="files")
    def read_file() -> str:
        return "content"

    await start(server)
    try:
        assert "MCP server available" not in capsys.readouterr().out
        mcp.enabled = True
        mcp.permissions["files"] = True
        assert capsys.readouterr().out.count("MCP server available") == 1
        key = mcp.http.secret
    finally:
        await server.stop()

    await start(server)
    try:
        assert mcp.enabled is True
        assert mcp.permissions["files"] is True
        assert mcp.http.secret == key
        out = capsys.readouterr().out
        assert out.count("MCP server available") == 1
        assert f"MCP server available at {mcp.http.url}" in out
        assert str(server.port) in mcp.http.url
        async with aiohttp.ClientSession() as session:
            message = rpc("tools/call", {"name": "read_file"})
            status, body = await post(session, server, message)
            assert status == 200
            assert body["result"]["content"][0]["text"] == "content"
    finally:
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["on_server_ready", "later"])
async def test_server_mcp_first_used_once_the_server_runs(monkeypatch, caplog, when):
    """An application that builds its agent access as the server gets ready,
    or later: what it exposes is checked once it is exposed, and each message
    is logged once."""
    monkeypatch.setenv("TRAME_ARGS", "--mcp-mutable activate")  # mounted, off

    class ReadyViewer(TrameComponent):
        @mcp_decorators.method(requires="undeclared")
        def reset_camera(self) -> str:
            """Reset the camera."""
            return "reset"

    server = new_server()
    built = []

    def expose(**_):
        viewer = ReadyViewer(server)
        viewer.mcp_expose("viewer")  # creates server.mcp
        built.append(viewer)

    if when == "on_server_ready":
        server.controller.on_server_ready.add(expose)
    with caplog.at_level(logging.INFO, logger="trame_mcp"):
        await start(server)
        if when == "later":
            expose()
            await asyncio.sleep(0)
    try:
        messages = [r.getMessage() for r in caplog.records]
        warned = [m for m in messages if "undeclared" in m]
        assert len(warned) == 1
        # (the type's name is qualified in the second run: the first's is taken)
        assert "ReadyViewer.reset_camera requires undeclared permissions" in warned[0]
        off = [m for m in messages if "agent access is off" in m]
        assert len(off) == 1
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_enabled_before_start_is_announced_when_ready(capsys):
    server = new_server()
    mcp = server.mcp
    mcp.configure(name="viewer", enabled=True)
    mcp.http.secret = "s3cret"
    assert "MCP server available" not in capsys.readouterr().out

    await start(server)
    try:
        out = capsys.readouterr().out
        assert out.count("MCP server available") == 1
        # shown, as the WebSocket secret is
        assert claude_command("viewer", mcp.http.url, "s3cret") in out
        assert "key generated" not in out
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_the_banner_follows_the_connection_information(capsys):
    """Apps started in main mode print the connection information when ready;
    the banner follows it, once."""
    from trame_server.utils.server import print_informations  # noqa: PLC0415

    server = new_server()
    server.mcp.enabled = True
    server.controller.on_server_ready.add(lambda **_: print_informations(server))
    await start(server)
    try:
        out = capsys.readouterr().out
        assert out.count("MCP server available") == 1
        assert out.index("App running at:") < out.index("MCP server available")
    finally:
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trame_args", "hinted"), [(None, True), ("--authKey s3cr3t", False)]
)
async def test_the_banner_hints_at_the_default_websocket_key(
    monkeypatch, capsys, trame_args, hinted
):
    """With wslink's default key, anyone can drive the app through the WebSocket:
    the banner says how to require a secret."""
    if trame_args is not None:
        monkeypatch.setenv("TRAME_ARGS", f"--mcp {trame_args}")
    server = new_server()
    server.mcp.enabled = True
    await start(server)
    try:
        out = capsys.readouterr().out
        assert out.count("MCP server available") == 1
        assert ("--authKey auto" in out) is hinted
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_no_mcp_serves_no_endpoint(monkeypatch, capsys):
    monkeypatch.setenv("TRAME_ARGS", "--no-mcp")
    server = new_server()
    mcp = server.mcp
    mcp.enabled = True
    assert mcp.locked == ("activate",)
    assert mcp.enabled is False

    await start(server)
    try:
        assert endpoint_mounted(server) is False
        mcp.enabled = True  # a UI switch, once running: still off
        assert mcp.enabled is False
        assert "MCP server available" not in capsys.readouterr().out
        async with aiohttp.ClientSession() as session:
            # No MCP route: only trame's static files answer
            status, allow = await status_of(session, server, method="GET")
            assert status == 404
            status, allow = await status_of(session, server)
            assert status in (404, 405)
            assert "POST" not in allow
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_no_mcp_without_server_mcp(monkeypatch):
    monkeypatch.setenv("TRAME_ARGS", "--no-mcp")
    server = new_server()
    await start(server)
    try:
        assert endpoint_mounted(server) is False
        async with aiohttp.ClientSession() as session:
            assert (await status_of(session, server, method="GET"))[0] == 404
        assert "activate" in server.mcp.locked
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_the_http_transport_switched_at_runtime(monkeypatch, capsys, caplog):
    """transports=[] with transport mutable: the route is there but answers 503
    and no banner prints, while agents in the process reach what the app
    declares. Adding http later serves it, and the banner prints then."""
    monkeypatch.setenv("TRAME_ARGS", "--mcp --mcp-mutable transport")
    server = new_server()
    mcp = server.mcp
    mcp.configure(enabled=True, transports=[])

    @mcp.tool
    def hello() -> str:
        """Say hi."""
        return "hi"

    with caplog.at_level(logging.INFO, logger="trame_mcp"):
        await start(server)
    try:
        assert endpoint_mounted(server) is True
        assert "MCP server available" not in capsys.readouterr().out
        assert (
            f"{mcp.http.url} is mounted, but the HTTP transport is off" in caplog.text
        )
        response = await mcp.protocol.handle(rpc("tools/call", {"name": "hello"}))
        assert response["result"]["content"] == [{"type": "text", "text": "hi"}]
        async with aiohttp.ClientSession() as session:
            status, body = await post(session, server)
            assert status == 503
            assert body["error"]["message"] == ("The HTTP transport is off")

            mcp.transports = ["http"]
            assert f"MCP server available at {mcp.http.url}" in capsys.readouterr().out
            assert (await post(session, server))[0] == 200

            mcp.transports = []
            assert (await post(session, server))[0] == 503
            mcp.transports = ["http"]
            assert "MCP server available" not in capsys.readouterr().out  # once
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_mutable_transport_keeps_the_route(monkeypatch):
    """With --mcp-mutable transport, --mcp-transport none only sets the starting
    value."""
    monkeypatch.setenv(
        "TRAME_ARGS", "--mcp --mcp-transport none --mcp-mutable transport"
    )
    server = new_server()
    await start(server)
    try:
        assert endpoint_mounted(server) is True
        mcp = server.mcp
        assert mcp.transports == ()
        assert "transport" not in mcp.locked
        mcp.transports = ["http"]
        async with aiohttp.ClientSession() as session:
            assert (await post(session, server))[0] == 200
    finally:
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("create", [False, True])
async def test_no_transport_serves_no_endpoint(monkeypatch, create):
    monkeypatch.setenv("TRAME_ARGS", "--mcp --mcp-transport none")
    server = new_server()
    if create:
        server.mcp  # noqa: B018
    await start(server)
    try:
        assert endpoint_mounted(server) is False
        mcp = server.mcp
        assert "transport" in mcp.locked
        mcp.transports = ["http"]
        assert mcp.transports == ()
        async with aiohttp.ClientSession() as session:
            assert (await status_of(session, server, method="GET"))[0] == 404
        # agents in the process only
        response = await mcp.protocol.handle(rpc("tools/list"))
        assert "result" in response
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_path_set_before_start(capsys):
    server = new_server()
    mcp = server.mcp
    mcp.configure(enabled=True)
    mcp.http.configure(path="api/mcp")
    assert mcp.http.path == "/api/mcp"

    await start(server)
    try:
        assert mcp.http.url == f"http://localhost:{server.port}/api/mcp"
        assert mcp.http.url in capsys.readouterr().out
        async with aiohttp.ClientSession() as session:
            status, _ = await post(session, server, path="/api/mcp")
            assert status == 200
            status, allow = await status_of(session, server, path="/mcp")
            assert "POST" not in allow
            assert status != 200
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_component_does_not_turn_mcp_on(capsys):
    """A component declaring methods for agents serves nothing until the app
    turns agent access on; building it does not even create server.mcp."""

    class EndpointViewer(TrameComponent):
        @mcp_decorators.method
        def reset_camera(self) -> str:
            """Reset the camera."""
            return "reset"

    server = new_server()
    viewer = EndpointViewer(server)
    assert server._mcp is None
    await start(server)
    try:
        assert "MCP server available" not in capsys.readouterr().out
        async with aiohttp.ClientSession() as session:
            status, _ = await post(session, server, rpc("tools/list"))
            assert status == 503
    finally:
        await server.stop()
    del viewer


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["localhost", "0.0.0.0"])
async def test_a_key_is_generated_at_start(capsys, host):
    server = new_server()
    mcp = server.mcp
    mcp.enabled = True
    assert mcp.http.secret is None

    await start(server, host=host)
    try:
        assert mcp.http.secret
        assert mcp.http.url == f"http://localhost:{server.port}/mcp"
        out = capsys.readouterr().out
        assert f"Bearer {mcp.http.secret}" in out
        assert "key generated for this run" in out

        async with aiohttp.ClientSession() as session:
            status, _ = await post(session, server, secret=None)
            assert status == 401
            status, _ = await post(session, server)
            assert status == 200
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_key_set_before_start_is_shown(monkeypatch, capsys):
    monkeypatch.setenv("TRAME_ARGS", "--mcp")
    server = new_server()
    mcp = server.mcp
    mcp.http.secret = "mine"
    await start(server)
    try:
        out = capsys.readouterr().out
        assert "MCP server available" in out
        assert "Bearer mine" in out
        assert "key generated" not in out
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_key_windows_shells_change_gets_bash_commands_only(monkeypatch, capsys):
    monkeypatch.setenv("TRAME_ARGS", "--mcp")
    server = new_server()
    mcp = server.mcp
    mcp.http.secret = "100%"
    await start(server)
    try:
        out = capsys.readouterr().out
        assert "Claude Code, bash or zsh" in out
        assert "Codex, bash or zsh" in out
        assert "cmd:" not in out
        assert "PowerShell:" not in out
        assert "No cmd or PowerShell commands" in out
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_mcp_hide_secret(monkeypatch, capsys):
    monkeypatch.setenv("TRAME_ARGS", "--mcp --mcp-hide-secret")
    server = new_server()
    mcp = server.mcp
    mcp.enabled = True
    await start(server)
    try:
        out = capsys.readouterr().out
        assert out.count("Bearer <secret>") == 4  # in every command
        assert "Codex, any shell" in out
        assert mcp.http.secret not in out
        assert "The MCP key is not shown (--mcp-hide-secret)." in out
        assert "key generated" not in out
    finally:
        await server.stop()
