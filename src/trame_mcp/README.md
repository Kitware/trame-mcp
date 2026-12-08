# How `trame_mcp` works

This package lets agents use a running trame app through MCP (Model Context
Protocol). This document explains its implementation, for the people and coding
agents who change it. What applications write, and why the API looks the way it
does, is in the **Agents (MCP)** guide of the trame documentation
(`docs/vitepress/guide/mcp/index.md` in
[Kitware/trame](https://github.com/Kitware/trame)). Module docstrings have the
details.

## What it serves

`server.mcp`, an instance of `MCP`, is the MCP server of a trame server. Agents
get:

- **Tools, resources and prompts** the application declares, with
  `@server.mcp.tool`, `server.mcp.resource(uri)` and `@server.mcp.prompt`, or
  the same decorators on a component's methods.
- **Objects**: instances of classes that inherit `MCPExposable` (from
  trame-common) and declare what agents see, such as components and
  trame-dataclass models. The app exposes objects under names
  (`server.mcp.expose_object()`, `component.mcp_expose()`), and agents reach
  further objects through their properties. A `state` object has the state keys
  the app exposes (`state.mcp_expose()`) as properties. Six generic tools, the
  _object tools_, work on all objects.

Nothing is served until agent access is on (`mcp.enabled`): in the app's code,
or at launch with `--mcp`. Installing this package turns nothing on. Agents in
other processes connect through a _transport_: the only one is HTTP, at `/mcp`
on the trame web server's port. Agents inside the app's process use
`server.mcp.client()`, under the same rules.

## Package map

| Module                | Contents                                                                                                                                                                        |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `hooks.py`            | What trame-server calls: the launch flags, creating `server.mcp`, and the server's bind and ready                                                                               |
| `core.py`             | `MCP`: its options, the registries of tools, resources and prompts, and its life cycle                                                                                          |
| `cli.py`              | The launch flags (`--mcp`, ...), read into a `LaunchOptions`                                                                                                                    |
| `endpoint/core.py`    | `MCPEndpoint`, the HTTP endpoint, independent of any web server: it takes an `HTTPRequest` and returns an `HTTPResponse`. `HTTPTransport` holds its options (`server.mcp.http`) |
| `endpoint/aiohttp.py` | Serves `MCPEndpoint` on aiohttp, trame's default web server                                                                                                                     |
| `protocol.py`         | `MCPProtocol`: the JSON-RPC dispatch, independent of the transport                                                                                                              |
| `client.py`           | `MCPClient`, the client for agents inside the process                                                                                                                           |
| `objects.py`          | `ObjectLayer`: what agents reach, and how it is read, written, called and replied with                                                                                          |
| `tools/objects.py`    | The object tools working on one object: `object_list`, `object_types`, `object_get`, `object_update`, `object_call`                                                             |
| `tools/batch.py`      | `object_batch`: steps that build, call and update, checked before any runs                                                                                                      |
| `typeinfo.py`         | What agents see of a class, and type names                                                                                                                                      |
| `schema.py`           | JSON Schemas from type hints, and validation of what agents send                                                                                                                |
| `budget.py`           | Keeps replies under `mcp.max_response_tokens`                                                                                                                                   |
| `content.py`          | Turns return values into MCP content                                                                                                                                            |
| `permissions.py`      | Capabilities the people running the app can deny agents                                                                                                                         |
| `progress.py`         | Progress notifications                                                                                                                                                          |
| `call_log.py`         | The log of what agents call (`--mcp-log`)                                                                                                                                       |

trame-common holds the declaration side and knows nothing about serving: the
decorators (`trame_common.decorators.mcp`) and `MCPExposable`
(`trame_common.obj.mcp`). `MCPExposable` stores what a class declares as plain
data, and gives each instance a process-wide id, `_id` (`"0x1"`, `"0x2"`, ...).
Types of classes adapt it through its `_mcp_*` hooks: components ask to be held
weakly (`_mcp_hold_weakly`), and trame-dataclass models give their fields, their
constructor, and `_mcp_settle()`, which waits for the work a change starts.
Models also convert a field's value as their client does (a `FieldEncoder`),
with `_mcp_encode_field(name, value)` and `_mcp_decode_field(name, value)`.
`MCPExposable` has no default for those two yet: the object layer calls them
when a class has them, and leaves values as they are otherwise. They move to
trame-common, as defaults that do that, when it next changes.

## Creation and life cycle

trame-server knows nothing of MCP beyond the four functions of `hooks.py`, which
it calls only when this package is installed (`trame_server.core._mcp_hooks`):
`add_arguments` adds the launch flags to `server.cli`, `create` makes
`server.mcp` on first access, and `bind` and `ready` follow the server's start.
Without the package, `server.mcp` raises `AttributeError`, so that
trame-common's `hasattr(server, "mcp")` checks pass over it, and `--mcp` stops
the server at start. Of the server's private attributes, this package reads only
`server._mcp`, the MCP if it was created.

```mermaid
sequenceDiagram
    autonumber
    participant App as Application
    participant S as trame Server
    participant W as wslink
    participant M as MCP

    App->>S: server.mcp (first use)
    S->>M: hooks.create(server)
    Note over M: reads the launch options
    App->>S: server.start()
    S->>W: create the web server
    W->>S: set_server
    S->>M: hooks.bind(server)
    Note over M: _start(), mounts /mcp
    W->>S: port_callback
    S->>M: hooks.ready(server)
    Note over M: checks the exposure,<br/>prints how to connect
```

- **Creation.** `server.mcp` is created on first use. The starting value of each
  setting comes in layers, each winning over the ones before: trame's defaults,
  `server.cli.set_defaults()` for the MCP flags, the app's code, and the launch
  flags (from the command line, or `TRAME_ARGS` like trame's other flags). The
  flags don't depend on when they are read, so they apply now: the app's
  assignments to what they set are ignored (`mcp.locked` names them). Before the
  server starts, an assignment records the app's own value.
- **Start.** `MCP._start()` runs when the server binds its port. The first time
  (`MCP._settle()`), it applies `server.cli.set_defaults()` where neither the
  flags nor the app's code set anything, so that the app can give them anywhere
  before, and settles `mcp.mutable`, through the same layers. From then on, only
  what it names (`activate`, `transport`, `permission-allow`, `permission-deny`)
  may change, whoever set it; by default, nothing. If no key was set, it
  generates the one agents must send (`mcp.http.secret`), which never changes
  after.
- **Mounting.** Then `hooks.bind` mounts `/mcp` with `endpoint/aiohttp.py` if
  agents in other processes may ever connect in this run: access and the HTTP
  transport are on, or `mcp.mutable` lets them turn on. aiohttp freezes its
  routes when it starts, so this is the last chance. Without `server.mcp`, it
  decides from the flags and `set_defaults()`. The endpoint answers 503 while
  access is off. wslink's other backends give trame no HTTP server to mount on:
  `generic` carries no HTTP at all, `jupyter` (trame-jupyterlab-extension) runs
  the app in the kernel while Jupyter's HTTP server is another process, and
  `tornado` doesn't hand trame its application. There, agents in the process use
  `server.mcp.client()`, and a host that owns an HTTP server can route requests
  to `MCPEndpoint` itself.
- **Ready.** Once the port is known (`port_callback`), `MCP._on_ready()` logs
  likely exposure mistakes (`ObjectLayer.audit`) the first time, and prints how
  to connect if access is on.

A stop and start, as in Jupyter, runs both again, but only the parts of each
run: the new address is announced, and what changed while the server ran
(`enabled`, the permissions...) is kept, as the state is.

An `MCP` created after the server started runs `_start()` from its constructor,
announces access at once if it is live, and checks the exposure on the next turn
of the loop, once the code that created it has exposed what it was created for.
Created in an `on_server_ready` callback, the ready hook checks it first.

**Child servers** (`server.create_child_server()`) share their root's MCP
server. As for `State` and `Controller`, a child's `server.mcp` is an `MCP`
built on its parent's, `MCP(server, internal=parent.mcp)`, which takes every
attribute from it through `share()`, except the translator: a child's object
names get its prefix, like its state keys. Values that aren't containers, such
as `enabled`, live in an `_MCPShared` instance, since a plain attribute can't be
shared by reference.

## Life of a request

Two things to know first:

- **Protocol revisions.** A client of MCP 2026-07-28 names its revision in each
  request's `_meta`, and has no session. Clients of earlier revisions open with
  `initialize`, and get a session id. Both are served.
- **The call lock.** Agent calls run one at a time: `MCPProtocol` holds a lock
  around each tool call, resource read and prompt get, unless the tool is marked
  `concurrent` or `mcp.concurrent_calls` is set.

An agent calls a tool over HTTP:

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent
    participant E as MCPEndpoint
    participant P as MCPProtocol
    participant T as Tool

    A->>E: POST /mcp (through endpoint/aiohttp.py)
    Note over E: Origin, key,<br/>enabled and transport on, JSON body
    E->>P: handle(message)
    Note over P: enabled (every request),<br/>permissions, arguments<br/>against the schema
    P->>T: call, under the call lock,<br/>inside "with server.state"
    T-->>P: return value
    P-->>E: JSON-RPC response
    E-->>A: JSON, or Server-Sent Events<br/>once progress was reported
```

- `MCPEndpoint` checks the request before reading its body. The docstring of
  `endpoint/core.py` gives the reason for each check.
- `MCPProtocol._execute` runs every tool call. It validates the arguments
  (`schema.py`). A parameter typed with an object class receives an object id
  from the agent, which it replaces with the object.
- `with server.state:` flushes what the call changed, for resources and prompts
  too. An HTTP request never triggers a flush by itself, so without it, the
  changes would neither reach browsers nor run `@state.change` reactions.
- While access is off, every request is refused: over HTTP with a 503 before the
  protocol sees it, and in the protocol with `MCPDisabledError`, whose `data` is
  `{"reason": "disabled"}`, for every other way in.
- A request is cancelled when its client disconnects. Clients before 2026-07-28
  can also send `notifications/cancelled`, which reaches only the requests of
  their session: `MCPProtocol.handle`'s `session` is the connection a request
  came on. A 2026-07-28 request over HTTP is a scope of its own, which no
  notification can name, as that revision cancels by closing the request.
- `MCPClient` hands its requests to `MCPProtocol.handle()` directly, so every
  rule after the HTTP checks applies to agents inside the process too.

## The object layer (`objects.py`)

**Exposure.** A name holds what it exposes in one of three ways (`SourceType`):
strongly, weakly (components, so that exposing one doesn't keep it alive), or as
a function returning the object, called on every request.

**The graph.** For each call, `ObjectLayer._graph()` computes what agents reach.
It starts from the named objects and follows the properties agents see that hold
objects, inside lists, tuples, sets and dict values. The resulting `Graph` maps
each id to `(object, writable)`. It isn't cached, so it always matches what the
app holds, with nothing to invalidate; its cost grows with what is reachable.

**Read-only.** A name exposed with `read_only=True` lets agents read what it
reaches but not change it. An object is writable when a writable path reaches
it. Reached only through read-only names, it can be read and run its read-only
methods, and only read-only callables can take it.

**Types.** `typeinfo.py` turns what trame-common stores about a class into what
agents see, and gives each type a name unique in the app. Members whose
permissions are denied are left out.

**The object tools** (`tools/`) are added on the first exposure, so objects
coming and going never change the tool list. They work through the layer:

| Tool            | Does                                                                                           |
| --------------- | ---------------------------------------------------------------------------------------------- |
| `object_list`   | Lists the names, paged                                                                         |
| `object_types`  | Indexes the types, or describes types and members                                              |
| `object_get`    | Reads an object, and the objects up to `depth` references away                                 |
| `object_update` | Writes properties, after validating every value                                                |
| `object_call`   | Calls a method. It takes the call lock itself, so the method's own `concurrent` option decides |
| `object_batch`  | Validates every step, then runs them under one lock                                            |

**Replies** are `{"result", "objects", "more"}`: `result` refers to objects by
id, and `objects` holds each object read, once. A call's result that no name
reaches is listed in `unattached`, since its id works in that reply only; within
a batch, later steps reach what earlier steps built or returned (`BatchScope`).
`budget.py` keeps a reply under `max_response_tokens` by leaving out the objects
farthest from what was read first. `more` lists what was cut, with the call that
returns it.

**Settling.** After a call or an update, the layer awaits the object's
`_mcp_settle()`, so that the reply includes what the change derived.

## Design decisions to keep

- `MCPEndpoint` stays independent of the web server, so a host can serve it on
  its own.
- The endpoint always requires a key (`mcp.http.secret`), generated at start
  unless set, even when the server listens on loopback only: other users of the
  machine reach loopback, and so does a reverse proxy forwarding requests from
  the network. A page that rebinds its domain to 127.0.0.1 doesn't know the key
  either. The `Origin` check also stops other web pages, and the JSON body
  forces a CORS preflight that is never granted.
- These checks cover `/mcp` only. Browser pages drive the app through a
  WebSocket that wslink serves on the same port, and it accepts wslink's public
  default key unless the app is launched with `--authKey` or `--authKeyFile`, so
  other pages and hosts can drive the app too. Turning on agent access leaves
  that key alone, so that existing deployments keep working; the connection
  instructions point it out instead.
- The MCP key has the WebSocket key's options, `--mcp-auth-key` (`auto` for a
  random one), `--mcp-auth-key-file`, which wins, and `--mcp-hide-secret`, but
  stays a separate key: the WebSocket's goes in browser URLs, and an agent
  holding it could get around `--mcp-permission-deny` through the WebSocket.
- Clients are never told the tool list changed (`listChanged: false`). It
  changes only when the app adds or removes a tool, or a permission changes, and
  a call to a tool no longer offered is refused with the reason.
- Calls run one at a time by default, and each call flushes the state.
- `mcp.name` holds letters, digits, `_` and `-` only: agents build tool names
  from it (`mcp__<name>__<tool>`), and the printed Codex command uses it as a
  TOML key. The default, the trame server's name, is made to fit.
- `mcp.http.allowed_origins` are kept and compared as browsers send origins:
  lower-case, without a default port.
- Replies stay under `max_response_tokens`, and what is cut says how to get it.
  Values inside are cut before keys are left out.
- Agents get JSON values only, as trame's clients get only what msgpack holds:
  the application converts anything else itself, numpy included, or declares how
  (a model field's `FieldEncoder`), and nothing is guessed. Tuples and sets are
  arrays, as their schemas say. NaN and infinity have no JSON form: JavaScript's
  parser would refuse the whole reply. A result that can't be sent is an error
  saying that the call ran, logged as the application's bug; a property is
  listed in its object's `errors` instead.
- The launch flags have the last word over the app's defaults, for `mcp.mutable`
  too. Nothing is mutable by default: once the server runs, a value changes only
  if `mcp.mutable` names it, whoever set it, so a plain `python app.py` keeps
  agents off for the whole run. The key never changes once the server runs. An
  assignment that can't apply is ignored, with a warning while the server runs
  (likely a switch in the app's UI that does nothing), and at INFO before, when
  a launch flag overrides the app as it should.
- Permissions are two lists, an allow list and a deny list, and deny always
  wins. A layer replaces what lower layers say only of the permissions it names,
  unless it gives a sentinel, which acts on every permission: `none` empties the
  allow list, `all` puts everything on the deny list. Once running, a switch
  edits the lists, and each list changes only if mutable: a fixed allow list
  with a mutable deny list gives the app a switch within what the person running
  it allowed.
- A `--mcp-permission-deny` name the app doesn't declare refuses every call, so
  that a typo can't leave something allowed. A `--mcp-permission-allow` typo is
  only reported, since it leaves agents with less.

## Where to change what

| To                                       | Change                                                                                                                |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Add a launch flag                        | `cli.py` (`add_arguments`, `LaunchOptions`, `to_launch_options`), then apply it in `MCP._apply_launch_options`        |
| Add an option to `server.mcp`            | A field in `_MCPShared`, and a property on `MCP`                                                                      |
| Serve on another web server              | A module in `endpoint/` that turns its requests into `HTTPRequest`s for `MCPEndpoint.post`, mounted from `hooks.bind` |
| Add a transport                          | Its name in `TRANSPORTS` (`core.py`), and code feeding `MCPProtocol.handle()`, as `client.py` does                    |
| Serve a new MCP method                   | The handler tables in `MCPProtocol.__init__`                                                                          |
| Change the object tools or their replies | `tools/` (their descriptions are its `*_DESCRIPTION` constants), `objects.py` and `budget.py`                         |
| Support a new type in signatures         | `schema.py`: `type_to_schema`, `validate`, `from_json`                                                                |
| Change what agents see of a class        | `typeinfo.py`                                                                                                         |
