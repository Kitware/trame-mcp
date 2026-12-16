"""The object layer with components and the state object (models are tested
in trame-dataclass)."""

import asyncio
import gc
import itertools
import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import pytest
from trame.app import TrameComponent, get_server
from trame_common.decorators import mcp
from trame_common.obj.mcp import Field, MCPExposable

from trame_mcp.tools import OBJECT_TOOLS

# The class of a Path here: PosixPath, or WindowsPath on Windows
PATH = type(Path()).__name__

_counter = itertools.count()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("TRAME_ARGS", "--mcp")  # agent access on
    return get_server(f"test_mcp_objects_{next(_counter)}")


async def call(server, name, **arguments):
    """``(value, is_error)`` of a tools/call, as an agent reads it."""
    response = await server.mcp.protocol.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    result = response["result"]
    content = result["content"]
    text = content[0]["text"] if content else None
    try:
        value = json.loads(text) if text is not None else None
    except json.JSONDecodeError:
        value = text
    return value, bool(result.get("isError"))


async def ok(server, name, **arguments):
    value, error = await call(server, name, **arguments)
    assert not error, value
    return value


async def fails(server, name, **arguments):
    value, error = await call(server, name, **arguments)
    assert error, value
    return value


def read(reply):
    """The object a reply's result refers to, as its entry plus its id."""
    obj_id = reply["result"]["id"]
    return {"id": obj_id, **reply["objects"][obj_id]}


# -----------------------------------------------------------------------------
# Classes (names are process-wide for agents: keep them unique in the suite)
# -----------------------------------------------------------------------------


class Viewport(TrameComponent):
    """A 3D view of the scene. It shows what is loaded."""

    def __init__(self, server, background="black"):
        super().__init__(server)
        self._background = background
        self.calls = []

    @mcp.method
    def set_view_up(self, axis: Literal["x", "y", "z"]) -> str:
        """Orient the camera so this axis points up."""
        self.calls.append(axis)
        return f"up {axis}"

    @mcp.method(read_only=True)
    def describe_view(self) -> dict:
        """What the view shows."""
        return {"background": self._background}

    @mcp.method
    async def wait(self, seconds: Annotated[float, {"minimum": 0}] = 0) -> str:
        return f"waited {seconds}"

    @mcp.method(read_only=True)
    def echo(self, value: float | int | str) -> str:  # noqa: PYI041 (the point)
        return f"{type(value).__name__} {value}"

    @mcp.property
    def background(self) -> Annotated[str, "Background color"]:
        return self._background

    @background.setter
    def background(self, value):
        if value == "boom":
            msg = "cannot"
            raise RuntimeError(msg)
        self._background = value

    @mcp.property
    def size(self) -> int:
        """Pixels across."""
        return 300


class Desk(TrameComponent):
    """Holds the viewports."""

    def __init__(self, server):
        super().__init__(server)
        self.views = []

    @mcp.property
    def active(self) -> Viewport | None:
        return self.views[0] if self.views else None

    @mcp.method
    def pick(self, view: Viewport) -> Viewport:
        """Make a viewport the active one."""
        self.views.remove(view)
        self.views.insert(0, view)
        return view


class Plain(TrameComponent):
    def do(self): ...


class Locked(Viewport, mcp=False):
    pass


# -----------------------------------------------------------------------------
# Exposure
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reached_once_named(server):
    view = Viewport(server)
    assert server.mcp.get_tool("object_get") is None  # built is not exposed

    view.mcp_expose("view")
    assert set(OBJECT_TOOLS) <= {t.name for t in server.mcp.list_tools()}

    assert await ok(server, "object_list") == {
        "objects": {"view": {"type": "Viewport"}}
    }
    index = await ok(server, "object_types")
    assert index["types"]["Viewport"] == {
        "about": "A 3D view of the scene.",
        "properties": ["background", "size"],
        "methods": ["set_view_up", "describe_view", "wait", "echo"],  # as defined
    }

    value = await ok(server, "object_get", target=view._id)
    assert value == {
        "result": {"id": view._id},
        "objects": {
            view._id: {
                "type": "Viewport",
                "names": ["view"],
                "values": {"background": "black", "size": 300},
            }
        },
    }


@pytest.mark.asyncio
async def test_names(server):
    left, right = Viewport(server), Viewport(server)
    left.mcp_expose("left")
    left.mcp_expose("main")
    right.mcp_expose("right")

    value = read(await ok(server, "object_get", target="main"))
    assert value["id"] == left._id
    assert value["names"] == ["left", "main"]
    assert (await ok(server, "object_list"))["objects"] == {
        "left": {"type": "Viewport"},
        "main": {"type": "Viewport"},
        "right": {"type": "Viewport"},
    }

    with pytest.raises(ValueError, match="starts with a letter"):
        left.mcp_expose("1st")
    with pytest.raises(ValueError, match="reserved"):
        left.mcp_expose("state")
    with pytest.raises(TypeError, match="declares nothing"):
        server.mcp.expose_object(Plain(server), "plain")
    with pytest.raises(TypeError, match="takes a component"):
        server.mcp.expose_object(3, "three")

    server.mcp.unexpose_object("main")
    assert read(await ok(server, "object_get", target="left"))["names"] == ["left"]
    with pytest.raises(KeyError):
        server.mcp.unexpose_object("main")

    message = await fails(server, "object_get", target="viewer")
    assert message == (
        'Unknown object "viewer". Objects: left, right (or an object id); '
        "object_list() lists them all."
    )


@pytest.mark.asyncio
async def test_getter_follows_reassignment(server):
    first, second = Viewport(server, "red"), Viewport(server, "blue")
    holder = {"active": first}
    server.mcp.expose_object(lambda: holder["active"], "active_viewer")

    value = await ok(server, "object_get", target="active_viewer")
    assert value["result"] == {"id": first._id}
    holder["active"] = second
    value = await ok(server, "object_get", target="active_viewer")
    assert value["result"] == {"id": second._id}
    holder["active"] = None
    message = await fails(server, "object_get", target="active_viewer")
    assert "currently empty" in message


@pytest.mark.asyncio
async def test_unexpose_and_unbind(server):
    view = Viewport(server)
    view.mcp_expose("view")
    view.mcp_unexpose()
    assert "Unknown object" in await fails(server, "object_get", target=view._id)
    assert "Unknown object" in await fails(server, "object_get", target="view")

    other = Viewport(server)
    other.mcp_expose("other")
    await ok(server, "object_get", target=other._id)
    other._unbind_annotated_methods()
    assert "Unknown object" in await fails(server, "object_get", target=other._id)


@pytest.mark.asyncio
async def test_components_are_held_weakly(server):
    view = Viewport(server)
    view.mcp_expose("view")
    _id = view._id
    del view
    gc.collect()
    assert await ok(server, "object_list") == {"objects": {"view": {"type": None}}}
    assert "Unknown object" in await fails(server, "object_get", target=_id)
    Viewport(server).mcp_expose("view")  # the name is free again


class Pair(MCPExposable, tuple, mcp={"description": "Two numbers"}):
    """Asks to be held weakly, like a component, but a tuple can't be."""

    _mcp_hold_weakly = True

    @mcp.property
    def first(self) -> int:
        return self[0]


@pytest.mark.asyncio
async def test_an_object_that_cannot_be_held_weakly_is_held_strongly(server):
    server.mcp.expose_object(Pair((1, 2)), "pair")
    gc.collect()
    reply = await ok(server, "object_get", target="pair")
    assert read(reply)["values"] == {"first": 1}


class Lens(MCPExposable, mcp={"description": "A camera lens"}):
    """A plain class: it mixes in MCPExposable, with no server of its own."""

    def __init__(self):
        self._zoom = 1.0

    @mcp.property
    def zoom(self) -> float:
        return self._zoom

    @zoom.setter
    def zoom(self, value: float):
        self._zoom = value

    @mcp.method
    def reset(self) -> str:
        """Zoom back out."""
        self._zoom = 1.0
        return "Reset"


class Filter(MCPExposable, mcp={"description": "A filter with fields"}):
    """Fields with converters, as a package's type of class gives them
    (trame-dataclass models): agents get values as the class encodes them."""

    def __init__(self):
        self.cutoff = Path("/data")  # a field holding what JSON cannot

    @classmethod
    def _mcp_field_names(cls):
        return ("cutoff",)

    @classmethod
    def _mcp_fields(cls):
        return {"cutoff": Field("cutoff", None, {"read_only": False})}

    @classmethod
    def _mcp_encode_field(cls, name, value):
        assert name == "cutoff"
        return value.as_posix()

    @classmethod
    def _mcp_decode_field(cls, name, value):
        assert name == "cutoff"
        if not value.startswith("/"):
            msg = f"{value!r} is not absolute"
            raise ValueError(msg)
        return Path(value)


@pytest.mark.asyncio
async def test_fields_go_through_their_class_encoding(server):
    item = Filter()
    server.mcp.expose_object(item, "filter")
    value = read(await ok(server, "object_get", target="filter"))
    assert value["values"] == {"cutoff": "/data"}

    await ok(server, "object_update", target="filter", values={"cutoff": "/scans"})
    assert item.cutoff == Path("/scans")
    message = await fails(
        server, "object_update", target="filter", values={"cutoff": "scans"}
    )
    assert message == "Nothing was applied: cutoff: ValueError: 'scans' is not absolute"
    assert item.cutoff == Path("/scans")


class Limits(MCPExposable, mcp={"description": "Fields whose writes may fail"}):
    """As a model whose synchronous watcher raises: the field's value is stored,
    then the watcher fails."""

    def __init__(self):
        self.low = 0
        self._high = 0

    @property
    def high(self):
        return self._high

    @high.setter
    def high(self, value):
        self._high = value
        if value < self.low:
            msg = "high is below low"
            raise ValueError(msg)

    @classmethod
    def _mcp_field_names(cls):
        return ("low", "high")

    @classmethod
    def _mcp_fields(cls):
        return {n: Field(n, int, {"read_only": False}) for n in ("low", "high")}


@pytest.mark.asyncio
async def test_a_field_write_that_raises_says_what_was_applied(server):
    limits = Limits()
    server.mcp.expose_object(limits, "limits")
    message = await fails(
        server, "object_update", target="limits", values={"low": 5, "high": 1}
    )
    assert message == (
        f"Setting Limits {limits._id}.high failed: ValueError: high is below low; "
        f"applied: low"
    )
    assert limits.low == 5


class Vault(MCPExposable, mcp={"description": "Its own field hook"}):
    """A class giving its fields' options itself, a permission as a string."""

    def __init__(self):
        self.key = "k"

    @classmethod
    def _mcp_field_names(cls):
        return ("key",)

    @classmethod
    def _mcp_fields(cls):
        return {"key": Field("key", str, {"read_only": False, "requires": "files"})}


@pytest.mark.asyncio
async def test_permissions_a_class_gives_itself_are_names(server):
    server.mcp.permissions.declare("files", "Read files")
    vault = Vault()
    server.mcp.expose_object(vault, "vault")
    steps = [{"update": "vault", "values": {"key": "k2"}}]
    await ok(server, "object_batch", steps=steps)
    assert vault.key == "k2"
    server.mcp.permissions["files"] = False
    assert "values" not in read(await ok(server, "object_get", target="vault"))
    await fails(server, "object_batch", steps=steps)


@pytest.mark.asyncio
async def test_any_class_can_mix_in_exposable(server):
    server.mcp.expose_object(Lens(), "lens")
    gc.collect()  # held: unlike a component's, nothing else keeps it alive
    await ok(server, "object_update", target="lens", values={"zoom": 2.5})
    assert read(await ok(server, "object_get", target="lens"))["values"] == {
        "zoom": 2.5
    }
    assert await ok(server, "object_call", target="lens", method="reset") == "Reset"
    described = (await ok(server, "object_types", type_names=["Lens"]))["types"]
    assert described["Lens"]["description"] == "A camera lens"

    class Leaky(MCPExposable, mcp={"methods": ["mcp_expose"]}):
        pass

    with pytest.raises(ValueError, match="part of trame's API"):
        server.mcp.describe(Leaky)


class Shelf(TrameComponent):
    """Holds viewports in nested containers."""

    def __init__(self, server):
        super().__init__(server)
        self._rows = {"top": [Viewport(server), Viewport(server)]}

    @mcp.property
    def rows(self) -> dict[str, list[Viewport]]:
        return self._rows

    @mcp.method(read_only=True)
    def distinct(self) -> set[Viewport]:
        """The viewports, once each."""
        return set(self._rows["top"])


class Rack(TrameComponent):
    def __init__(self, server):
        super().__init__(server)
        self.views = [Viewport(server, "red"), Viewport(server, "blue")]

    @mcp.method(read_only=True)
    def listed(self) -> list[Viewport]:
        return self.views


@pytest.mark.asyncio
async def test_references_follow_indexes_from_either_end(server):
    rack = Rack(server)  # names hold components weakly
    rack.mcp_expose("rack")

    async def background(reference):
        steps = [
            {"call": "rack", "method": "listed", "as": "v"},
            {"call": reference, "method": "describe_view"},
        ]
        value, error = await call(server, "object_batch", steps=steps)
        return value if error else value["results"][1]["background"]

    assert await background("@v.0") == "red"
    assert await background("@v.1") == "blue"
    assert await background("@v.-1") == "blue"
    assert await background("@v.-2") == "red"
    for index in ("2", "-3", "1_0", " 1", "+1", "\u0661", "x"):
        message = await background(f"@v.{index}")
        assert f"@v has 2 items, no index {index!r}" in message, message


@pytest.mark.asyncio
async def test_objects_nested_in_containers_are_reached(server):
    shelf = Shelf(server)
    shelf.mcp_expose("shelf")
    top = [view._id for view in shelf._rows["top"]]
    reply = await ok(server, "object_get", target="shelf", depth=2)
    rows = read(reply)["values"]["rows"]
    assert sorted(ref["id"] for ref in rows["top"]) == sorted(top)
    assert set(top) <= reply["objects"].keys()
    assert read(await ok(server, "object_get", target=top[0]))["id"] == top[0]

    # A set of objects comes back as references too, not as text
    reply = await ok(server, "object_call", target="shelf", method="distinct")
    assert sorted(ref["id"] for ref in reply["result"]) == sorted(top)


@pytest.mark.asyncio
async def test_a_name_exposes_one_object(server, caplog):
    view, other = Viewport(server), Viewport(server)
    with pytest.raises(TypeError, match="each under its own name"):
        server.mcp.expose_object([view, other], "views")

    view.mcp_expose("view", description="The main view.")
    view.mcp_expose("view", read_only=True)  # the same object: new options
    listed = (await ok(server, "object_list"))["objects"]
    assert listed["view"] == {"type": "Viewport", "read_only": True}
    with pytest.raises(ValueError, match=f"'view' already exposes Viewport {view._id}"):
        other.mcp_expose("view")

    def active():
        return other

    server.mcp.expose_object(active, "active")
    server.mcp.expose_object(active, "active", read_only=True)
    with pytest.raises(ValueError, match="'active' already exposes a function"):
        server.mcp.expose_object(lambda: other, "active")

    # Withdrawn, the name is free
    view.mcp_unexpose()
    other.mcp_expose("view")
    assert read(await ok(server, "object_get", target="view"))["id"] == other._id

    # A function returning something else exposes nothing
    server.mcp.expose_object(lambda: [view], "listed")
    listed = (await ok(server, "object_list"))["objects"]
    assert listed["listed"] == {"type": None}
    assert "'listed' exposes a list" in caplog.text


@pytest.mark.asyncio
async def test_descriptions(server):
    left, right = Viewport(server), Viewport(server)
    left.mcp_expose("left", description="The view on the left. It shows the input.")
    right.mcp_expose("right", description="The view on the right.", read_only=True)
    listed = (await ok(server, "object_list"))["objects"]
    assert listed == {
        "left": {
            "type": "Viewport",
            "description": "The view on the left. It shows the input.",
        },
        "right": {
            "type": "Viewport",
            "read_only": True,
            "description": "The view on the right.",
        },
    }

    # The connection instructions keep the first sentence
    response = await server.mcp.protocol.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert (
        "Objects: left (Viewport: The view on the left.), right (Viewport, "
        "read-only: The view on the right.); object_list() lists them"
        in response["result"]["instructions"]
    )

    with pytest.raises(TypeError, match="description must be a string"):
        left.mcp_expose("main", description=3)


# -----------------------------------------------------------------------------
# Read-only
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_only_component(server):
    view = Viewport(server)
    view.mcp_expose("view", read_only=True)

    for target in ("view", view._id):
        value = read(await ok(server, "object_get", target=target))
        assert value["read_only"] is True
        message = await fails(
            server,
            "object_call",
            target=target,
            method="set_view_up",
            args={"axis": "y"},
        )
        assert "read-only" in message
        assert "describe_view" in message
        assert await ok(server, "object_call", target=target, method="describe_view")
        message = await fails(
            server, "object_update", target=target, values={"background": "white"}
        )
        assert "read-only" in message
    assert view.calls == []

    # A writable name wins
    view.mcp_expose("editable")
    assert await ok(
        server, "object_call", target=view._id, method="set_view_up", args={"axis": "x"}
    )


@pytest.mark.asyncio
async def test_read_only_function_covers_its_result(server):
    views = [Viewport(server), Viewport(server)]
    server.mcp.expose_object(lambda: views[0], "first", read_only=True)

    message = await fails(
        server,
        "object_call",
        target=views[0]._id,
        method="set_view_up",
        args={"axis": "y"},
    )
    assert "read-only" in message
    listed = (await ok(server, "object_list"))["objects"]
    assert listed == {"first": {"type": "Viewport", "read_only": True}}
    assert "Unknown object" in await fails(
        server, "object_get", target=views[1]._id
    )  # not what it returns

    # A writable name wins
    views[0].mcp_expose("editable")
    assert await ok(
        server,
        "object_call",
        target=views[0]._id,
        method="set_view_up",
        args={"axis": "x"},
    )


# -----------------------------------------------------------------------------
# object_list and object_types
# -----------------------------------------------------------------------------


class Base3D(TrameComponent):
    """The base of 3D things."""

    @mcp.method
    def reset(self) -> None:
        """Back to defaults."""

    @mcp.property
    def shape(self) -> str:
        return "base"


class Derived3D(Base3D):
    @mcp.method
    def spin(self, turns: int = 1) -> None:
        """Spin it."""


@pytest.mark.asyncio
async def test_describe_types_and_members(server):
    derived = Derived3D(server)
    derived.mcp_expose("thing")

    index = await ok(server, "object_types")
    assert index["types"]["Derived3D"] == {"methods": ["spin"], "extends": "Base3D"}
    assert index["types"]["Base3D"] == {
        "about": "The base of 3D things.",
        "properties": ["shape"],
        "methods": ["reset"],
    }

    full = await ok(server, "object_types", type_names=["Derived3D"])
    assert full["types"]["Derived3D"] == {
        "extends": "Base3D",
        "properties": {},
        "methods": {
            "spin": {
                "description": "Spin it.",
                "parameters": {
                    "type": "object",
                    "properties": {"turns": {"type": "integer", "default": 1}},
                    "additionalProperties": False,
                },
            }
        },
    }
    inherited = await ok(
        server, "object_types", type_names=["Derived3D"], include_inherited=True
    )
    assert set(inherited["types"]["Derived3D"]["methods"]) == {"reset", "spin"}
    assert inherited["types"]["Derived3D"]["properties"]["shape"] == {
        "type": "string",
        "read_only": True,
    }

    member = await ok(server, "object_types", type_names=["Base3D.reset"])
    assert member == {
        "types": {
            "Base3D": {
                "methods": {
                    "reset": {
                        "description": "Back to defaults.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": False,
                        },
                    }
                }
            }
        }
    }
    # Types only: an object's name is unknown here
    message = await fails(server, "object_types", type_names=["thing"])
    assert "Unknown types or members: thing" in message

    # Every wrong name, in one reply
    message = await fails(server, "object_types", type_names=["Nope", "Base3D.nope"])
    assert "Unknown types or members: Nope" in message
    assert "No member Base3D.nope" in message


@pytest.mark.asyncio
async def test_describe_parameters_and_returns(server):
    desk = Desk(server)
    desk.mcp_expose("desk")
    described = await ok(server, "object_types", type_names=["Desk"])
    desk = described["types"]["Desk"]
    # Object-typed values read the same everywhere: {"object": "T"}
    assert desk["properties"]["active"] == {
        "anyOf": [{"object": "Viewport"}, {"type": "null"}],
        "read_only": True,
    }
    pick = desk["methods"]["pick"]
    assert pick["parameters"]["properties"]["view"] == {"object": "Viewport"}
    assert pick["returns"] == {"object": "Viewport"}


def test_server_describe(server):
    assert server.mcp.describe(Plain) is None
    described = server.mcp.describe(Viewport)
    assert described["properties"]["background"] == {
        "type": "string",
        "description": "Background color",
    }
    assert described["properties"]["size"]["read_only"] is True
    assert described["methods"]["wait"]["parameters"]["properties"]["seconds"] == {
        "type": "number",
        "minimum": 0,
        "default": 0,
    }


@pytest.mark.asyncio
async def test_type_name_collision(server, caplog):
    def make():
        class Shared(TrameComponent):
            @mcp.method
            def go(self): ...

        return Shared

    first, second = make(), make()
    a, b = first(server), second(server)
    a.mcp_expose("a")
    b.mcp_expose("b")
    with caplog.at_level(logging.WARNING, logger="trame_mcp"):
        listed = (await ok(server, "object_list"))["objects"]
    assert listed["a"]["type"] == "Shared"
    qualified = listed["b"]["type"]
    assert qualified.startswith("test_mcp_objects.") or qualified.endswith(".Shared")
    assert qualified != "Shared"
    assert "Two classes agents see are named Shared" in caplog.text


@pytest.mark.asyncio
async def test_type_name_collision_after_start(server, caplog, run_server):
    await run_server(server)

    def make():
        class Latecomer(TrameComponent):
            @mcp.method
            def go(self): ...

        return Latecomer

    first, second = make(), make()
    late = first(server)
    late.mcp_expose("late")
    with caplog.at_level(logging.WARNING, logger="trame_mcp"):
        await ok(server, "object_types")  # warned once agents look at types
    assert "Two classes agents see are named Latecomer" in caplog.text
    assert first is not second


# -----------------------------------------------------------------------------
# Class options
# -----------------------------------------------------------------------------


class Holder(TrameComponent, mcp={"description": "Holds things.", "all_methods": True}):
    def visible(self) -> str:
        return "yes"

    def _private(self): ...

    @property
    def count(self) -> int:
        return 3

    @mcp.method
    def also(self): ...


class Wide(Holder, mcp={"methods": {"visible": False}, "properties": ["count"]}):
    pass


@pytest.mark.asyncio
async def test_class_options(server):
    built = [Holder(server), Wide(server)]  # held: names hold them weakly
    for i, obj in enumerate(built):
        obj.mcp_expose(f"thing_{i}")
    described = await ok(server, "object_types", type_names=["Holder", "Wide"])
    holder = described["types"]["Holder"]
    assert holder["description"] == "Holds things."
    assert set(holder["methods"]) == {"also", "visible"}
    assert holder["properties"] == {}
    # What a subclass drops of its base is false
    wide = described["types"]["Wide"]
    assert wide == {
        "extends": "Holder",
        "properties": {"count": {"type": "integer", "read_only": True}},
        "methods": {"visible": False},
    }
    index = (await ok(server, "object_types"))["types"]["Wide"]
    assert index == {"properties": ["count"], "lacks": ["visible"], "extends": "Holder"}
    described = await ok(
        server, "object_types", type_names=["Wide"], include_inherited=True
    )
    assert set(described["types"]["Wide"]["methods"]) == {"also"}
    assert len(built) == 2


class Pipeline(TrameComponent):
    @mcp.method(annotations={"destructiveHint": True})
    def clear(self) -> None:
        """Remove every
        node."""

    @mcp.method(annotations={"readOnlyHint": True, "idempotentHint": True})
    def status(self) -> str:
        return "ok"


@pytest.mark.asyncio
async def test_method_annotations_and_docstrings(server):
    pipeline = Pipeline(server)
    pipeline.mcp_expose("pipeline", read_only=True)
    described = await ok(server, "object_types", type_names=["Pipeline"])
    methods = described["types"]["Pipeline"]["methods"]
    assert list(methods) == ["clear", "status"]
    assert methods["clear"]["description"] == "Remove every node."
    assert methods["clear"]["annotations"] == {"destructiveHint": True}
    # readOnlyHint is read_only
    assert methods["status"]["read_only"] is True
    assert methods["status"]["annotations"] == {"idempotentHint": True}
    assert await ok(server, "object_call", target="pipeline", method="status") == "ok"


@pytest.mark.asyncio
async def test_mcp_describe_on_a_class_you_dont_own(server):
    class Library(TrameComponent):
        def reset(self) -> None:
            """Reset it."""

        def other(self): ...

    with pytest.raises(TypeError, match="declares nothing"):
        Library(server).mcp_expose("lib")
    Library.mcp_describe(description="From a library.", methods=["reset"])
    lib = Library(server)
    lib.mcp_expose("lib")
    value = await ok(server, "object_types", type_names=["Library"])
    assert value["types"]["Library"]["description"] == "From a library."
    assert set(value["types"]["Library"]["methods"]) == {"reset"}
    assert await ok(server, "object_call", target=lib._id, method="reset") is None


# -----------------------------------------------------------------------------
# object_get, object_update, object_call
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_references_and_depth(server):
    desk = Desk(server)
    desk.mcp_expose("desk")
    view = Viewport(server)
    desk.views.append(view)  # reached through desk.active
    value = await ok(server, "object_get", target=desk._id)
    # Not read: a reference with its type
    assert read(value)["values"] == {"active": {"id": view._id, "type": "Viewport"}}
    assert list(value["objects"]) == [desk._id]
    value = await ok(server, "object_get", target=desk._id, depth=2)
    # Read: a reference by id, the object in "objects"
    assert read(value)["values"] == {"active": {"id": view._id}}
    assert value["objects"][view._id]["values"]["background"] == "black"
    value = await ok(server, "object_get", target=view._id, properties=["size"])
    assert read(value)["values"] == {"size": 300}
    message = await fails(server, "object_get", target=view._id, properties=["nope"])
    assert "has no properties ['nope']" in message


@pytest.mark.asyncio
async def test_update(server):
    view = Viewport(server)
    view.mcp_expose("view")
    assert await ok(
        server, "object_update", target=view._id, values={"background": "white"}
    ) == {"id": view._id, "updated": ["background"]}
    assert view.background == "white"

    message = await fails(
        server, "object_update", target=view._id, values={"size": 3, "nope": 1}
    )
    assert message.startswith("Nothing was applied.")
    assert "size (read-only)" in message
    assert "nope (unknown)" in message
    # Methods may change what can't be written
    assert message.endswith(
        "Writable: background. Methods: set_view_up, describe_view, wait, echo; "
        'object_types(["Viewport"]) says what they do.'
    )
    message = await fails(server, "object_update", target=view._id, values={"nope": 1})
    assert message.endswith("Writable: background")
    message = await fails(
        server, "object_update", target=view._id, values={"background": 3}
    )
    assert message == "Nothing was applied: background: expected string, got integer"

    message = await fails(
        server, "object_update", target=view._id, values={"background": "boom"}
    )
    assert message.startswith(f"Setting Viewport {view._id}.background failed")


@pytest.mark.asyncio
async def test_call(server):
    view = Viewport(server)
    view.mcp_expose("view")
    assert (
        await ok(
            server,
            "object_call",
            target=view._id,
            method="set_view_up",
            args={"axis": "z"},
        )
        == "up z"
    )
    assert (
        await ok(
            server, "object_call", target=view._id, method="wait", args={"seconds": 2}
        )
        == "waited 2.0"
    )
    message = await fails(
        server, "object_call", target=view._id, method="set_view_up", args={"axis": "w"}
    )
    assert message == (
        'Invalid arguments for Viewport.set_view_up: args.axis: must be one of "x", '
        '"y", "z", got "w"'
    )
    # A union keeps the value's own type: an int for float | int
    for given, shown in ((20, "int 20"), (2.5, "float 2.5"), ("a", "str a")):
        assert (
            await ok(
                server,
                "object_call",
                target=view._id,
                method="echo",
                args={"value": given},
            )
            == shown
        )
    message = await fails(server, "object_call", target=view._id, method="nope")
    assert message == (
        f'{view._id} (type Viewport) has no method "nope"; '
        'object_types(["Viewport"]) lists its methods.'
    )


@pytest.mark.asyncio
async def test_call_with_object_arguments(server):
    desk = Desk(server)
    desk.mcp_expose("desk")
    first, second = Viewport(server), Viewport(server)
    second.mcp_expose("second")
    desk.views.extend([first, second])

    value = await ok(
        server, "object_call", target=desk._id, method="pick", args={"view": "second"}
    )
    value = read(value)
    assert value["id"] == second._id
    assert value["names"] == ["second"]
    assert desk.active is second

    message = await fails(
        server, "object_call", target=desk._id, method="pick", args={"view": desk._id}
    )
    assert message == f'args.view: "{desk._id}" has type Desk, not Viewport'
    message = await fails(
        server, "object_call", target=desk._id, method="pick", args={"view": "999"}
    )
    assert "is not the id or name of an object agents can reach" in message


@pytest.mark.asyncio
async def test_object_parameters_in_unions(server):
    desk, view = Desk(server), Viewport(server)
    desk.mcp_expose("desk")
    view.mcp_expose("view")

    @server.mcp.tool
    def kind(target: Viewport | Desk) -> str:
        """The kind of an object."""
        return type(target).__name__

    @server.mcp.tool
    def reset(target: Literal["all"] | Viewport) -> str:
        """Reset one viewport, or all."""
        return target if isinstance(target, str) else type(target).__name__

    @server.mcp.tool
    def label(target: str | Viewport) -> str:
        """Label a viewport, or free text."""
        return f"text {target}" if isinstance(target, str) else "viewport"

    assert await ok(server, "kind", target="view") == "Viewport"
    assert await ok(server, "kind", target=desk._id) == "Desk"
    assert await ok(server, "reset", target="all") == "all"
    assert await ok(server, "reset", target="view") == "Viewport"
    message = await fails(server, "reset", target="desk")
    assert message == 'arguments.target: "desk" has type Desk, not Viewport'
    assert await ok(server, "label", target="view") == "viewport"
    assert await ok(server, "label", target="desk") == "text desk"

    plain = Plain(server)  # a component agents don't see
    message = await fails(server, "kind", target=plain._id)
    assert message == (
        f'arguments.target: "{plain._id}" is not the id or name of an object agents '
        f"can reach (an object of type Viewport or Desk is expected)"
    )


@pytest.mark.asyncio
async def test_first_class_tool_with_object_parameter(server):
    right = Viewport(server, "white")
    right.mcp_expose("right")

    @server.mcp.tool
    def screenshot(viewer: Viewport) -> str:
        """A picture of a viewer."""
        return f"picture of {viewer.background}"

    assert await ok(server, "screenshot", viewer="right") == "picture of white"

    @server.mcp.tool
    def viewers() -> dict:
        """The viewers."""
        return {"right": right, "count": 1}

    @server.mcp.tool
    def first_viewer() -> Viewport:
        """The first viewer."""
        return right

    value = await ok(server, "viewers")
    assert value["result"] == {"right": {"id": right._id}, "count": 1}
    assert value["objects"][right._id]["values"]["background"] == "white"
    value = read(await ok(server, "first_viewer"))
    assert value["values"]["background"] == "white"
    assert value["names"] == ["right"]
    tools = await server.mcp.protocol.handle(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )
    schema = next(
        t["inputSchema"] for t in tools["result"]["tools"] if t["name"] == "screenshot"
    )
    # Clients read a plain string with what it names
    assert schema["properties"]["viewer"] == {
        "type": "string",
        "description": "Viewport object, by id or name",
    }


@pytest.mark.asyncio
async def test_a_concurrent_method_runs_while_a_call_holds_the_lock(server):
    release = asyncio.Event()
    log = []

    class Worker(TrameComponent):
        @mcp.method
        async def hold(self) -> str:
            log.append("hold:start")
            await release.wait()
            log.append("hold:end")
            return "held"

        @mcp.method(read_only=True, concurrent=True)
        async def peek(self) -> str:
            log.append("peek")
            return "peeked"

    worker = Worker(server)
    worker.mcp_expose("worker")
    client = server.mcp.client()

    def calling(method):
        return client.call_tool("object_call", {"target": "worker", "method": method})

    holding = asyncio.ensure_future(calling("hold"))
    await asyncio.sleep(0)  # hold takes the lock
    result = await asyncio.wait_for(calling("peek"), 1)
    assert result["content"][0]["text"] == "peeked"
    release.set()
    await holding
    assert log == ["hold:start", "peek", "hold:end"]


# -----------------------------------------------------------------------------
# Permissions
# -----------------------------------------------------------------------------


class Secret(TrameComponent):
    def __init__(self, server):
        super().__init__(server)
        self._path = "/a"

    @mcp.method(requires="files")
    def load(self, path: str) -> str:
        return path

    @mcp.property(requires="files")
    def path(self) -> str:
        return self._path

    @mcp.property
    def script(self) -> str:
        return "print()"

    @script.setter(requires="scripts")
    def script(self, value): ...


@pytest.mark.asyncio
async def test_permissions(server):
    permissions = server.mcp.permissions
    permissions.declare("files", "Read files on this computer")
    permissions.declare("scripts", "Run Python code the agent writes", requires="files")
    secret = Secret(server)
    secret.mcp_expose("secret")

    full = (await ok(server, "object_types", type_names=["Secret"]))["types"]["Secret"]
    assert full["methods"]["load"]["requires"] == ["files"]
    assert full["properties"]["path"]["requires"] == ["files"]
    assert full["properties"]["script"]["requires"] == ["scripts"]

    permissions["scripts"] = False
    full = (await ok(server, "object_types", type_names=["Secret"]))["types"]["Secret"]
    assert full["properties"]["script"] == {"type": "string", "read_only": True}
    message = await fails(
        server, "object_update", target=secret._id, values={"script": "x"}
    )
    assert "script (read-only: permission scripts is off)" in message

    permissions["files"] = False
    full = (await ok(server, "object_types", type_names=["Secret"]))["types"]["Secret"]
    assert "load" not in full["methods"]
    assert "path" not in full["properties"]
    value = read(await ok(server, "object_get", target=secret._id))
    assert value["values"] == {"script": "print()"}
    message = await fails(
        server, "object_call", target=secret._id, method="load", args={"path": "/"}
    )
    assert message == (
        'Secret.load: permission "files" (Read files on this computer) is off; only '
        "the people running the app can turn it on."
    )
    instructions = server.mcp.client().instructions
    assert "files (Read files on this computer)" in instructions


# -----------------------------------------------------------------------------
# The state object
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_state(server, run_server):
    state = server.state
    state.resolution = 6
    state.color = "red"
    await run_server(server)  # flushes run once it is ready
    seen = []

    @state.change("resolution")
    def on_resolution(resolution, **_):
        seen.append(resolution)

    state.mcp_expose(
        "resolution",
        type=int,
        schema={"minimum": 3, "maximum": 60},
        description="Facets of the cone",
    )
    state.mcp_expose("color", read_only=True)

    assert await ok(server, "object_list") == {"objects": {"state": {"type": "State"}}}
    index = await ok(server, "object_types")
    assert index["types"]["State"] == {"properties": ["resolution", "color"]}
    full = await ok(server, "object_types", type_names=["State"])
    assert full["types"]["State"]["properties"] == {
        "resolution": {
            "type": "integer",
            "minimum": 3,
            "maximum": 60,
            "description": "Facets of the cone",
        },
        "color": {"read_only": True},
    }

    assert await ok(server, "object_get", target="state") == {
        "result": {"id": "state"},
        "objects": {
            "state": {"type": "State", "values": {"resolution": 6, "color": "red"}}
        },
    }
    assert await ok(
        server, "object_update", target="state", values={"resolution": 24}
    ) == {"id": "state", "updated": ["resolution"]}
    assert state.resolution == 24
    assert seen == [24]

    message = await fails(
        server, "object_update", target="state", values={"resolution": 2, "color": "b"}
    )
    assert "color (read-only)" in message
    message = await fails(
        server, "object_update", target="state", values={"resolution": 2}
    )
    assert message == "Nothing was applied: resolution: must be at least 3, got 2"
    assert state.resolution == 24

    state.mcp_unexpose("resolution", "color")
    assert "Unknown object" in await fails(server, "object_get", target="state")


@pytest.mark.asyncio
async def test_state_of_child_servers(server):
    child = server.create_child_server(prefix="left_")
    child.state.background = "black"
    child.state.mcp_expose("background", type=str)
    value = read(await ok(server, "object_get", target="state"))
    assert value["values"] == {"left_background": "black"}
    await ok(server, "object_update", target="state", values={"left_background": "w"})
    assert child.state.background == "w"


@pytest.mark.asyncio
async def test_child_servers_translate_names(server):
    """As they do state keys: a component built on each child server exposes
    each instance under its own name."""
    left = server.create_child_server(prefix="left_")
    right = server.create_child_server(prefix="right_")
    left_view, right_view = Viewport(left), Viewport(right)
    left_view.mcp_expose("viewer")
    right_view.mcp_expose("viewer")
    left.mcp.expose_object(lambda: left_view, "active")

    assert (await ok(server, "object_list"))["objects"] == {
        "left_viewer": {"type": "Viewport"},
        "right_viewer": {"type": "Viewport"},
        "left_active": {"type": "Viewport"},
    }
    assert read(await ok(server, "object_get", target="right_viewer"))["id"] == (
        right_view._id
    )
    with pytest.raises(ValueError, match="'left_viewer' already exposes"):
        left.mcp.expose_object(right_view, "viewer")

    left.mcp.unexpose_object("active")
    assert "left_active" not in (await ok(server, "object_list"))["objects"]


def test_context_cannot_be_exposed(server):
    with pytest.raises(RuntimeError, match="server-only"):
        server.context.mcp_expose("secret")


# -----------------------------------------------------------------------------
# object_batch
# -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_batch(server):
    desk = Desk(server)
    view = Viewport(server)
    desk.views.append(view)
    desk.mcp_expose("desk")
    server.state.mcp_expose("zoom", type=float)

    value = await ok(
        server,
        "object_batch",
        steps=[
            {"call": "desk", "method": "pick", "args": {"view": view._id}, "as": "v"},
            {"update": "@v", "values": {"background": "white"}},
            {"call": "@v", "method": "set_view_up", "args": {"axis": "x"}},
            {"update": "state", "values": {"zoom": 2}},
        ],
    )
    assert value == {
        "results": [
            {"id": view._id},
            {"id": view._id, "updated": ["background"]},
            "up x",
            {"id": "state", "updated": ["zoom"]},
        ],
        "objects": {view._id: {"type": "Viewport"}},  # links only, and none
    }
    value = await ok(
        server,
        "object_batch",
        steps=[{"call": "desk", "method": "pick", "args": {"view": view._id}}],
        results="full",
    )
    assert value["objects"][view._id]["values"]["background"] == "white"
    assert view.background == "white"
    assert server.state.zoom == 2.0

    message = await fails(
        server,
        "object_batch",
        steps=[
            {"call": "desk", "method": "pick", "args": {"view": view._id}},
            {"update": view._id, "values": {"background": "boom"}},
        ],
    )
    assert message.startswith(
        f"steps[1] (update {view._id}) failed: Setting Viewport {view._id}.background"
    )
    assert ". Step 0 stays applied (no rollback); its result: " in message
    assert ".." not in message
    # The first step: its own error, alone
    message = await fails(
        server,
        "object_batch",
        steps=[{"update": view._id, "values": {"size": 3}}],
    )
    assert message == (
        f"steps[0] (update {view._id}) failed: Nothing was applied. Rejected on "
        f"Viewport {view._id}: size (read-only). Writable: background. Methods: "
        f'set_view_up, describe_view, wait, echo; object_types(["Viewport"]) '
        f"says what they do."
    )

    message = await fails(server, "object_batch", steps=[{"new": "Viewport"}])
    assert 'no type "Viewport" can be built' in message
    message = await fails(
        server, "object_batch", steps=[{"update": "@x", "values": {}}]
    )
    assert "names no earlier step" in message


class Tile(TrameComponent, mcp={"constructor": "default"}):
    """A tile on the wall."""

    @mcp.property
    def label(self) -> str:
        return getattr(self, "_label", "")

    @label.setter
    def label(self, value: str):
        self._label = value


class Poster(TrameComponent):
    """A poster on the wall."""

    @mcp.constructor
    @classmethod
    def hang(cls, server, title: str) -> "Poster":
        """Hang a new poster."""
        poster = cls(server)
        poster.title = title
        return poster

    @mcp.method(read_only=True)
    def caption(self) -> str:
        return self.title


class Wall(TrameComponent):
    def __init__(self, server):
        super().__init__(server)
        self._tiles = []
        self._posters = []

    # What agents build is reached through these properties
    @mcp.property
    def tiles(self) -> list[Tile]:
        return list(self._tiles)

    @mcp.property
    def posters(self) -> list[Poster]:
        return list(self._posters)

    @mcp.method
    def add(self, tile: Tile) -> int:
        self._tiles.append(tile)
        return len(self._tiles)


@pytest.mark.asyncio
async def test_agents_create_components(server):
    wall = Wall(server)
    wall.mcp_expose("wall")

    types = (await ok(server, "object_types", type_names=["Tile", "Poster"]))["types"]
    tile_new, poster_new = types["Tile"]["constructor"], types["Poster"]["constructor"]
    assert tile_new["parameters"]["properties"] == {}  # Tile(server)
    assert poster_new["description"] == "Hang a new poster."
    assert list(poster_new["parameters"]["properties"]) == ["title"]

    value = await ok(
        server,
        "object_batch",
        steps=[
            {"new": "Tile", "as": "t"},
            {"update": "@t", "values": {"label": "north"}},
            {"call": "wall", "method": "add", "args": {"tile": "@t"}},
            {"new": "Poster", "args": {"title": "Hello"}, "as": "p"},
            {"call": "@p", "method": "caption"},
        ],
    )
    results = value["results"]
    assert results[2] == 1
    assert results[4] == "Hello"
    (tile,) = wall._tiles
    assert isinstance(tile, Tile)
    assert tile.server is server
    assert tile.label == "north"
    assert results[0] == {"id": tile._id}

    # A step's name is checked before it is used, whatever its type
    for name in (["t"], {"t": 1}, "1t", "t\n"):
        message = await fails(
            server, "object_batch", steps=[{"new": "Tile", "as": name}]
        )
        assert message == (
            "Nothing was applied: steps[0].as: expected a name of letters, digits "
            "and underscores"
        )
    message = await fails(
        server,
        "object_batch",
        steps=[{"new": "Tile", "as": "t"}, {"new": "Tile", "as": "t"}],
    )
    assert message.endswith("steps[1].as: 't' already names an earlier step")


class Memo(TrameComponent, mcp={"constructor": "default"}):
    """A memo, which no object holds."""

    @mcp.property
    def text(self) -> str:
        return getattr(self, "_text", "")

    @text.setter
    def text(self, value: str):
        self._text = value


class SealedMemo(Memo, mcp=False):
    pass


@pytest.mark.asyncio
async def test_agents_use_any_class_marked_for_them(server):
    """Marking a class lets agents describe and build it, whether or not they
    reach an object of it; mcp=False withdraws it."""
    wall = Wall(server)
    wall.mcp_expose("wall")
    assert "Memo" not in (await ok(server, "object_types"))["types"]

    described = (await ok(server, "object_types", type_names=["Memo"]))["types"]
    assert "constructor" in described["Memo"]
    value = await ok(
        server,
        "object_batch",
        steps=[
            {"new": "Memo", "as": "m"},
            {"update": "@m", "values": {"text": "hi"}},
        ],
    )
    memo_id = value["results"][0]["id"]
    assert value["unattached"] == [{"id": memo_id}]

    message = await fails(server, "object_types", type_names=["SealedMemo"])
    assert message.startswith("Unknown types or members: SealedMemo.")
    message = await fails(server, "object_batch", steps=[{"new": "SealedMemo"}])
    assert 'no type "SealedMemo" can be built; types with a constructor: ' in message
    assert {"Memo", "Poster", "Tile"} <= set(message.split(": ")[-1].split(", "))


class Stats(TrameComponent):
    """Statistics of a selection."""

    @mcp.property
    def label(self) -> str:
        return getattr(self, "_label", "stats")

    @label.setter
    def label(self, value: str):
        self._label = value

    @mcp.method(read_only=True)
    def summary(self) -> str:
        return f"{self.label}: mean 3.2"


class Lab(TrameComponent):
    def __init__(self, server):
        super().__init__(server)
        self._made, self._kept = [], []

    @mcp.property
    def kept(self) -> list[Stats]:
        return list(self._kept)

    @mcp.method(read_only=True)
    def compute(self) -> Stats:
        """New statistics, which no name reaches."""
        self._made.append(Stats(self.server))  # held by the app, not exposed
        return self._made[-1]

    @mcp.method
    def keep(self, stats: Stats) -> int:
        self._kept.append(stats)
        return len(self._kept)


@pytest.mark.asyncio
async def test_what_a_call_returns_and_no_name_reaches(server):
    lab = Lab(server)
    lab.mcp_expose("lab")

    # Alone: read, and listed, since its id works in this reply only
    value = await ok(server, "object_call", target="lab", method="compute")
    stats_id = value["result"]["id"]
    assert value["unattached"] == [{"id": stats_id}]
    assert value["objects"][stats_id]["values"] == {"label": "stats"}
    assert "Unknown object" in await fails(server, "object_get", target=stats_id)

    # In a batch, later steps reach it: as a target, and as an argument
    value = await ok(
        server,
        "object_batch",
        steps=[
            {"call": "lab", "method": "compute", "as": "s"},
            {"update": "@s", "values": {"label": "kept"}},
            {"call": "@s", "method": "summary"},
            {"call": "lab", "method": "keep", "args": {"stats": "@s"}},
            {"call": "lab", "method": "compute", "as": "t"},
        ],
    )
    kept, dropped = lab._made[-2:]
    assert value["results"][2:4] == ["kept: mean 3.2", 1]
    assert lab._kept == [kept]
    assert value["unattached"] == [{"id": dropped._id}]  # kept is attached now

    # Reached through a read-only name, what it returns is read-only too
    lab.mcp_unexpose()
    server.mcp.expose_object(lab, "lab", read_only=True)
    message = await fails(
        server,
        "object_batch",
        steps=[
            {"call": "lab", "method": "compute", "as": "s"},
            {"update": "@s", "values": {"label": "x"}},
        ],
    )
    assert "read-only" in message
    assert await ok(
        server,
        "object_batch",
        steps=[
            {"call": "lab", "method": "compute", "as": "s"},
            {"call": "@s", "method": "summary"},
        ],
    ) == {
        "results": [{"id": lab._made[-1]._id}, "stats: mean 3.2"],
        "objects": {lab._made[-1]._id: {"type": "Stats", "read_only": True}},
        "unattached": [{"id": lab._made[-1]._id}],
    }


@pytest.mark.asyncio
async def test_an_app_tool_lists_what_no_name_reaches(server):
    lab = Lab(server)

    @server.mcp.tool
    def fresh_stats() -> Stats:
        return lab.compute()

    value = await ok(server, "fresh_stats")
    assert value["unattached"] == [{"id": lab._made[-1]._id}]


# -----------------------------------------------------------------------------
# Response budget and instructions
# -----------------------------------------------------------------------------


class Gauge(TrameComponent):
    def __init__(self, server, count):
        super().__init__(server)
        self.count = count

    @mcp.property
    def samples(self) -> list[int]:
        return list(range(self.count))

    @mcp.property
    def label(self) -> str:
        return "x" * 1000


@pytest.mark.asyncio
async def test_unrequested_values_are_capped(server):
    gauge = Gauge(server, 240)
    gauge.mcp_expose("gauge")
    value = await ok(server, "object_get", target="gauge")
    assert read(value)["values"]["samples"] == list(range(20))
    assert len(read(value)["values"]["label"]) == 400
    assert value["more"] == {
        f"{gauge._id}.samples": '20 of 240 items shown; object_get("gauge", '
        'properties=["samples"]) for all',
        f"{gauge._id}.label": '400 of 1000 characters shown; object_get("gauge", '
        'properties=["label"]) for all',
    }
    value = await ok(server, "object_get", target="gauge", properties=["samples"])
    assert read(value)["values"]["samples"] == list(range(240))
    assert "more" not in value


@pytest.mark.asyncio
async def test_replies_fit_the_budget(server):
    server.mcp.max_response_tokens = 500  # 2000 characters
    gauge = Gauge(server, 5000)
    gauge.mcp_expose("gauge")
    value = await ok(
        server, "object_get", target=gauge._id, properties=["samples", "label"]
    )
    assert len(json.dumps(value)) <= 2000
    assert "to fit the response budget" in value["more"][f"{gauge._id}.samples"]
    with pytest.raises(ValueError, match="at least 500"):
        server.mcp.max_response_tokens = 10


class Crowd(TrameComponent):
    def __init__(self, server, kind):
        super().__init__(server)
        self.members = kind(Viewport(server) for _ in range(30))

    @mcp.property
    def members_held(self) -> list[Viewport] | set[Viewport]:
        return self.members


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [list, set])
async def test_a_capped_value_reads_only_the_objects_it_shows(server, kind):
    crowd = Crowd(server, kind)
    crowd.mcp_expose("crowd")
    value = await ok(server, "object_get", target="crowd", depth=2)
    shown = [ref["id"] for ref in read(value)["values"]["members_held"]]
    assert len(shown) == 20
    assert value["more"][f"{crowd._id}.members_held"].startswith("20 of 30 items shown")
    assert set(value["objects"]) == {crowd._id, *shown}
    if kind is set:  # in the order of their ids
        assert shown == sorted(shown, key=lambda i: (len(i), i))


class Ledger(TrameComponent):
    @mcp.property
    def entries(self) -> list[str]:
        return ["y" * 300] * 30


@pytest.mark.asyncio
async def test_cut_values_count_from_what_was_read(server):
    server.mcp.max_response_tokens = 500
    ledger = Ledger(server)
    ledger.mcp_expose("ledger")
    value = await ok(server, "object_get", target=ledger._id)
    # Capped to 20 items, then cut again to fit: the note counts the 30
    shown = len(read(value)["values"]["entries"])
    assert shown < 20
    assert value["more"][f"{ledger._id}.entries"] == (
        f'{shown} of 30 items shown; object_get("{ledger._id}", '
        f'properties=["entries"]) alone for more'
    )


class Survey(TrameComponent):
    @mcp.method(read_only=True)
    def cells(self, count: int) -> dict:
        return {f"cell_{i}": i for i in range(count)}

    @mcp.method(read_only=True)
    def record(self) -> dict:
        return {"id": 10**300, "notes": "y" * 3000, "log": list(range(1000))}


@pytest.mark.asyncio
async def test_large_dicts_fit_the_budget(server):
    server.mcp.max_response_tokens = 500  # 2000 characters
    survey = Survey(server)
    survey.mcp_expose("survey")

    # Many small values: keys are left out
    value = await ok(
        server, "object_call", target="survey", method="cells", args={"count": 2000}
    )
    assert len(json.dumps(value)) <= 2000
    shown = len(value["result"])
    assert 0 < shown < 2000
    assert list(value["result"]) == [f"cell_{i}" for i in range(shown)]
    assert value["more"] == (f"{shown} of 2000 keys shown to fit the response budget")

    # Values that can be cut are cut first, and every key stays
    value = await ok(server, "object_call", target="survey", method="record")
    assert len(json.dumps(value)) <= 2000
    assert list(value["result"]) == ["id", "notes", "log"]
    assert value["result"]["id"] == 10**300
    assert value["more"] == "shortened to fit the response budget"

    # Within the budget: as is, with no note
    value = await ok(
        server, "object_call", target="survey", method="cells", args={"count": 3}
    )
    assert value == {"cell_0": 0, "cell_1": 1, "cell_2": 2}


class Samples:
    """Like a numpy array: not JSON until the application converts it."""

    def tolist(self):
        return [1, 2]


class Scan(TrameComponent):
    @mcp.property
    def name(self) -> str:
        return "scan"

    @mcp.property
    def folder(self) -> str:
        return Path("/data")

    @mcp.property
    def samples(self) -> list[int]:
        return Samples()

    @mcp.property
    def tags(self) -> set[str]:
        return {"b", "a"}

    @mcp.property
    def mean(self) -> float:
        return float("nan")

    @mcp.method(read_only=True)
    def files(self) -> dict:
        return {"files": [Path("/data/a.vti")]}

    @mcp.method(read_only=True)
    def histogram(self) -> list:
        return Samples()


@pytest.mark.asyncio
async def test_values_json_cannot_hold(server, caplog):
    scan = Scan(server)
    scan.mcp_expose("scan")

    # A property: that one is not read, and the others are
    value = read(await ok(server, "object_get", target="scan"))
    assert value["values"] == {"name": "scan", "tags": ["a", "b"]}
    assert value["errors"] == {
        "folder": f"cannot be sent as JSON: {PATH} at folder",
        "samples": "cannot be sent as JSON: Samples at samples",
        "mean": "cannot be sent as JSON: nan at mean (JSON has no NaN or infinity)",
    }

    # A method's result: it ran, and the agent reads why it got nothing
    with caplog.at_level(logging.ERROR, logger="trame_mcp.objects"):
        message = await fails(server, "object_call", target="scan", method="files")
        assert message == (
            f"Scan.files ran, but its result cannot be sent as JSON: {PATH} at "
            "result.files[0]"
        )
        message = await fails(server, "object_call", target="scan", method="histogram")
        assert message == (
            "Scan.histogram ran, but its result cannot be sent as JSON: Samples at "
            "result"
        )
        message = await fails(
            server,
            "object_batch",
            steps=[
                {"call": "scan", "method": "files"},
                {"call": "scan", "method": "files"},
            ],
        )
        assert message.startswith(
            "steps[0] (call files on scan) failed: Scan.files ran, but its result "
            "cannot be sent as JSON"
        )
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 3  # one each, as the application's bugs they are


@pytest.mark.asyncio
async def test_instructions(server):
    views = [Viewport(server) for _ in range(25)]  # names hold them weakly
    for i, view in enumerate(views):
        view.mcp_expose(f"view_{i}")
    response = await server.mcp.protocol.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    text = response["result"]["instructions"]
    lines = text.split("\n")
    assert lines[0] == (
        "A live trame app, shared with its users: they see your changes at once."
    )
    assert lines[1].startswith("Objects: view_0 (Viewport), view_1 (Viewport)")
    assert lines[1].endswith(
        ", and 5 more; object_list() lists them, object_types() describes their types."
    )
    assert len(text) < 1000


@pytest.mark.asyncio
async def test_object_list_pages(server):
    server.mcp.max_response_tokens = 500  # 2000 characters
    views = [Viewport(server) for _ in range(60)]  # names hold them weakly
    for i, view in enumerate(views):
        view.mcp_expose(f"view_{i}", description="One of many views.")
    page = await ok(server, "object_list")
    assert len(json.dumps(page, separators=(",", ":"))) <= 2000
    shown = len(page["objects"])
    assert 1 < shown < 60
    assert page["more"] == {
        "objects": (
            f"1-{shown} of 60 listed to fit the response budget; "
            f"object_list(offset={shown}) lists the next ones"
        )
    }

    listed = dict(page["objects"])
    while "more" in page:
        page = await ok(server, "object_list", offset=len(listed))
        listed.update(page["objects"])
    assert list(listed) == [f"view_{i}" for i in range(60)]
    assert await ok(server, "object_list", offset=60) == {"objects": {}}


# -----------------------------------------------------------------------------
# First-class tools of a component built once
# -----------------------------------------------------------------------------


class Console(TrameComponent):
    """Only first-class tools: not an object."""

    @mcp.tool(read_only=True)
    def status(self) -> dict:
        """How the app is doing."""
        return {"ok": True}

    @mcp.resource("app://guide", mime_type="text/markdown")
    def guide(self) -> str:
        """How to use the app."""
        return "# Guide"

    @mcp.prompt
    def review(self, focus: str = "all") -> str:
        """Review the session."""
        return f"Review {focus}"


class Studio(TrameComponent):
    @mcp.method
    @mcp.tool(name="studio_reset")
    def reset(self) -> str:
        """Back to defaults."""
        return "reset"


class Archive(TrameComponent):
    @mcp.resource("app://archive", requires="files")
    def listing(self) -> str:
        return "a, b"

    @mcp.prompt(requires=["files"])
    def tidy(self) -> str:
        return "Tidy the archive"


@pytest.mark.asyncio
async def test_first_class_resources_and_prompts_take_permissions(server):
    server.mcp.permissions.declare("files", "Read files")
    Archive(server)
    assert server.mcp.get_resource("app://archive").requires == ("files",)
    assert server.mcp.get_prompt("tidy").requires == ("files",)
    server.mcp.permissions["files"] = False
    assert (await rpc(server, "resources/list"))["resources"] == []
    assert (await rpc(server, "prompts/list"))["prompts"] == []


async def rpc(server, method, **params):
    response = await server.mcp.protocol.handle(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )
    return response["result"]


@pytest.mark.asyncio
async def test_first_class_markers(server):
    console = Console(server)
    tools = (await rpc(server, "tools/list"))["tools"]
    assert [t["name"] for t in tools] == ["status"]  # not an object: no object tools
    assert tools[0]["annotations"] == {"readOnlyHint": True}
    assert await ok(server, "status") == {"ok": True}
    resources = (await rpc(server, "resources/list"))["resources"]
    assert resources == [
        {
            "uri": "app://guide",
            "name": "guide",
            "description": "How to use the app.",
            "mimeType": "text/markdown",
        }
    ]
    read = await rpc(server, "resources/read", uri="app://guide")
    assert read["contents"][0]["text"] == "# Guide"
    prompt = await rpc(server, "prompts/get", name="review", arguments={"focus": "x"})
    assert prompt["messages"][0]["content"]["text"] == "Review x"

    # Built once: a second one would take the same names
    with pytest.raises(ValueError, match="for components built once"):
        Console(server)
    assert server.mcp.get_tool("status").fn.__self__ is console

    # Unbinding removes them, so another can be built
    console._unbind_annotated_methods()
    assert server.mcp.get_tool("status") is None
    assert not server.mcp.list_resources()
    assert not server.mcp.list_prompts()
    second = Console(server)
    assert server.mcp.get_tool("status").fn.__self__ is second


def unwrapped(fn):
    """A decorator that leaves its own ``__name__`` (no ``functools.wraps``)."""

    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


class Toolbox(TrameComponent):
    @mcp.tool
    @unwrapped
    def reset_camera(self) -> str:
        return "reset"

    @mcp.tool
    @unwrapped
    def screenshot(self) -> str:
        return "png"

    @mcp.prompt
    @unwrapped
    def review(self) -> str:
        return "Review"


class Clash(TrameComponent):
    @mcp.tool
    @unwrapped
    def reset_camera(self) -> str:
        return "reset"

    @mcp.tool(name="object_get")
    def oops(self) -> str:
        return "never added"


@pytest.mark.asyncio
async def test_tools_are_named_after_their_attribute(server):
    def app_tools(mcp):
        return [t.name for t in mcp.list_tools() if t.name not in OBJECT_TOOLS]

    Toolbox(server)
    assert app_tools(server.mcp) == ["reset_camera", "screenshot"]
    assert [p.name for p in server.mcp.list_prompts()] == ["review"]
    assert await ok(server, "screenshot") == "png"

    # One that cannot be added: none are, and its own error says why
    other = get_server(f"test_mcp_objects_{next(_counter)}")
    with pytest.raises(ValueError, match="built-in object tool"):
        Clash(other)
    assert app_tools(other.mcp) == []


@pytest.mark.asyncio
async def test_a_method_can_be_both(server):
    studio = Studio(server)
    assert await ok(server, "studio_reset") == "reset"  # a tool needs no name
    studio.mcp_expose("studio")
    assert await ok(server, "object_call", target=studio._id, method="reset") == "reset"


@pytest.mark.asyncio
async def test_object_values_are_ids(server):
    desk = Desk(server)
    desk.mcp_expose("desk")
    message = await fails(
        server,
        "object_call",
        target=desk._id,
        method="pick",
        args={"view": {"id": "3"}},
    )
    assert message == (
        "Invalid arguments for Desk.pick: args.view: expected the id of an object "
        "of type Viewport, got object"
    )
