"""The object layer: the objects agents reach, and how they are read,
written and called.

Objects are:

- instances of ``MCPExposable`` classes, such as components
  (``TrameComponent``) and trame-dataclass models, whose class declares
  something. Agents reach them by the names the application
  gives them, or by id through the visible properties of an object they
  already reach;
- the ``state`` object, whose properties are the state keys the
  application exposes (``state.mcp_expose()``).

:class:`ObjectLayer` says which objects agents reach and whether they may
write them, reads and writes them, calls their methods, and shapes replies to
the response budget. The object tools (:mod:`trame_mcp.tools`) serve agents
through it.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import weakref
from dataclasses import dataclass, field
from enum import Enum

from trame_mcp import budget, progress, typeinfo
from trame_mcp.content import NotJSONError, is_json_scalar, json_key, to_json
from trame_mcp.schema import (
    ToolError,
    ValidationError,
    bind_arguments,
    error_text,
    from_json,
    function_input_schema,
    is_object,
    object_classes,
    resolve_object_arguments,
    return_hint,
    type_to_schema,
    validate,
)
from trame_mcp.typeinfo import (
    STATE_TYPE,
    Origin,
    Property,
    TypeInfo,
    is_visible,
    property_schema,
    reference_schema,
    subclasses,
    type_info,
    type_name,
)

logger = logging.getLogger(__name__)

__all__ = ["BatchScope", "NotFoundError", "ObjectLayer", "StateObject"]

STATE_NAME = "state"
NAME = re.compile(r"^[A-Za-z_]")
# Objects the connection instructions name
MAX_LISTED = 20


_HIDDEN = object()


async def settle(obj):
    """Wait for the work a change started, such as the watchers trame-dataclass runs
    in a task. Without this, the reply and the agent's next read would not reflect
    what that work derives."""
    if not is_object(obj):
        return
    try:
        await obj._mcp_settle()
    except Exception:
        # The change itself is applied: a failing watcher is the app's bug,
        # not the agent's, and must not read as "nothing was applied".
        logger.exception("A watcher of %s %s raised", type(obj).__name__, obj._id)


# -----------------------------------------------------------------------------
# The state object
# -----------------------------------------------------------------------------


class StateObject:
    """The ``state`` object: its properties are the trame state keys the app
    exposed (``server.state.mcp_expose()``), with their real names (a child
    server's prefix included)."""

    _id = STATE_NAME

    def __init__(self):
        self._keys = {}  # key -> Property
        self._info = None

    def __bool__(self):
        return bool(self._keys)

    def expose(self, key, *, type=None, schema=None, description=None, read_only=False):
        if not isinstance(read_only, bool):
            msg = "read_only must be True or False"
            raise TypeError(msg)
        var_schema, description = property_schema(
            type, {"schema": schema, "description": description}
        )
        self._keys[key] = Property(
            name=key,
            origin=Origin.STATE,
            schema=var_schema,
            description=description,
            writable=not read_only,
            type_def=type,
        )
        self._info = None

    def unexpose(self, *keys):
        for key in keys:
            self._keys.pop(key, None)
        self._info = None

    @property
    def info(self) -> TypeInfo:
        if self._info is None:
            self._info = TypeInfo(cls=None, visible=True, properties=dict(self._keys))
        return self._info


# -----------------------------------------------------------------------------
# Exposure
# -----------------------------------------------------------------------------


class SourceType(Enum):
    """How an exposed name holds what it was given (_Entry.source_type)."""

    STRONG = "strong"  # the object itself, held strongly
    WEAK = "weak"  # the object, held weakly: the name doesn't keep it alive
    GETTER = "getter"  # a function returning the object or None, on every request


class _Entry:
    """What a name exposes, and how it holds it (``source_type``):

    - ``STRONG``: the object itself, held strongly, as models are.
    - ``WEAK``: the object through a weak reference, for classes whose
      instances something else keeps alive while in use (``_mcp_hold_weakly``),
      as components are by the callbacks they bind. The name is :meth:`gone`
      once the object is collected.
    - ``GETTER``: a function returning the object, or None, called again on
      every request, so that ``lambda: self.active`` follows reassignment.

    :meth:`ObjectLayer.expose` picks the type. ``WEAK`` falls back to
    ``STRONG`` for an instance that can't be referenced weakly.
    """

    __slots__ = ("_value", "description", "read_only", "source_type")

    def __init__(self, source_type: SourceType, value, description, read_only):
        self.source_type = source_type
        self.description = description
        self.read_only = bool(read_only)
        if source_type == SourceType.WEAK:
            try:
                value = weakref.ref(value)
            except TypeError:  # no __weakref__: held
                self.source_type = SourceType.STRONG
        self._value = value

    def resolve(self):
        if self.source_type in (SourceType.WEAK, SourceType.GETTER):
            return self._value()
        return self._value

    def holds(self, obj):
        """Whether this entry names ``obj`` itself."""
        return (
            self.source_type in (SourceType.WEAK, SourceType.STRONG)
            and self.resolve() is obj
        )

    def exposes(self, source):
        """Whether ``source`` is what this entry was given."""
        if self.source_type == SourceType.GETTER:
            return self._value == source  # bound methods are rebuilt on access
        return self.resolve() is source

    def gone(self):
        """Whether the object this entry held weakly was garbage collected."""
        return self.source_type == SourceType.WEAK and self._value() is None


@dataclass
class Graph:
    """What agents reach now.

    ``objects`` maps ids to ``(object, writable)``; ``entries`` maps names
    to ``(value, read_only)``; ``names`` maps ids to the names exposing them.
    """

    objects: dict
    entries: dict
    names: dict = field(default_factory=dict)


@dataclass
class _Read:
    """An object read for a reply, with its raw property values."""

    obj: object
    writable: bool
    distance: int  # references away from what was read
    raw: dict
    errors: dict


class BatchScope:
    """What one ``object_batch`` holds: the results named with ``as``, and
    the objects its steps built or returned, which later steps reach (held
    until it ends)."""

    def __init__(self):
        self.names = {}
        self.built = {}  # _id -> model
        # (object, writable): writable when the method's target was
        self.returned = []

    def roots(self):
        """``(object, writable)`` for each object the steps built or returned."""
        return [*((obj, True) for obj in self.built.values()), *self.returned]


class NotFoundError(ToolError, LookupError):
    """An object, type, member or property the agent named does not exist. The
    message lists what does exist."""


class ObjectLayer:
    """The objects of one MCP server and the object tools."""

    def __init__(self, mcp):
        self._mcp = mcp
        self._entries = {}  # name -> _Entry
        self.state = StateObject()
        self._registered = False
        self._warned = weakref.WeakSet()  # classes warned about

    # -------------------------------------------------------------------------
    # Exposure (server.mcp)
    # -------------------------------------------------------------------------

    def remove(self, obj):
        """Withdraw every name exposing ``obj``."""
        for name in [n for n, e in self._entries.items() if e.holds(obj)]:
            del self._entries[name]

    def expose(self, source, name, description=None, read_only=False):
        if not isinstance(name, str) or not NAME.match(name):
            msg = f"An object name starts with a letter or an underscore, got {name!r}"
            raise ValueError(msg)
        if name == STATE_NAME:
            msg = (
                f"{STATE_NAME!r} is reserved for the state object "
                f"(server.state.mcp_expose())"
            )
            raise ValueError(msg)
        if description is not None and not isinstance(description, str):
            msg = f"description must be a string, got {type(description).__name__}"
            raise TypeError(msg)

        if is_object(source):
            if not is_visible(type(source)):
                cls = type(source).__name__
                msg = (
                    f"{cls} declares nothing for agents: mark its members with "
                    f"@mcp.method / @mcp.property, or use the mcp= class keyword "
                    f"(or {cls}.mcp_describe() for a class you don't own)"
                )
                raise TypeError(msg)
            source_type = (
                SourceType.WEAK if type(source)._mcp_hold_weakly else SourceType.STRONG
            )
        elif callable(source) and not isinstance(source, type):
            source_type = SourceType.GETTER
        else:
            msg = (
                "expose_object() takes a component, a model, or a function "
                f"returning one; got {type(source).__name__}. Expose the items "
                f"of a list each under its own name, or through a property of "
                f"an object."
            )
            raise TypeError(msg)

        current = self._entries.get(name)
        if current is not None and not current.gone() and not current.exposes(source):
            if current.source_type == SourceType.GETTER:
                held = "a function"
            else:
                held = self._label(current.resolve())
            msg = (
                f"{name!r} already exposes {held}; withdraw it first "
                f"(server.mcp.unexpose_object({name!r}))"
            )
            raise ValueError(msg)
        self._entries[name] = _Entry(source_type, source, description, read_only)
        self._ensure_tools()

    def unexpose(self, name):
        if self._entries.pop(name, None) is None:
            msg = f"No object is exposed as {name!r}"
            raise KeyError(msg)

    def expose_state(self, key, **options):
        self.state.expose(key, **options)
        self._ensure_tools()

    def exposes_anything(self):
        return bool(self._entries or self.state)

    # -------------------------------------------------------------------------
    # Reachability
    # -------------------------------------------------------------------------

    def _is_object(self, value):
        return is_object(value) and is_visible(type(value))

    def _info(self, obj) -> TypeInfo:
        if obj is self.state:
            return self.state.info
        return type_info(type(obj))

    def _type(self, obj) -> str:
        if obj is self.state:
            return STATE_TYPE
        return type_name(type(obj))

    def _label(self, obj) -> str:
        if obj is self.state:
            return STATE_NAME
        return f"{self._type(obj)} {obj._id}"

    def _read(self, obj, prop):
        if prop.origin == Origin.STATE:
            return self._mcp.server.state[prop.name]
        value = getattr(obj, prop.name)
        if prop.origin == Origin.FIELD:  # as the model's client gets it
            value = type(obj)._mcp_encode_field(prop.name, value)
        return value

    def _written(self, cls, prop, value, path, resolve):
        """``value``, validated JSON that an agent gives ``prop`` of ``cls``, as
        the property takes it: in the shape its type declares, with objects for
        their ids, and decoded by the model for a field, as its client's
        values are."""
        value = from_json(
            value, prop.type_def, resolve if prop.reference else None, path
        )
        if prop.origin != Origin.FIELD:
            return value
        try:
            return cls._mcp_decode_field(prop.name, value)
        except Exception as e:
            msg = f"{path}: {error_text(e)}"
            raise ValidationError(msg) from None

    def _readable(self, info):
        """``{name: Property}`` of the properties agents may read now: those
        whose permissions are on."""
        permissions = self._mcp.permissions
        return {
            name: prop
            for name, prop in info.properties.items()
            if permissions.allows(prop.requires)
        }

    def _children(self, obj):
        for prop in self._readable(self._info(obj)).values():
            if not prop.reference:
                continue
            try:
                value = self._read(obj, prop)
            except Exception:
                logger.debug("Reading %s.%s raised", self._type(obj), prop.name)
                continue
            yield from _objects_within(value, self._is_object)

    def _graph(self, scope=None) -> Graph:
        """Everything agents reach now: what names expose, and the objects
        visible properties refer to from there. An object is writable when a
        writable path reaches it."""
        entries = {}
        for name, entry in list(self._entries.items()):
            try:
                value = entry.resolve()
            except Exception:
                logger.exception("Resolving the object exposed as %r raised", name)
                value = None
            if value is not None and not self._is_object(value):
                logger.warning(
                    "%r exposes a %s, not a component or model agents can see",
                    name,
                    type(value).__name__,
                )
                value = None
            entries[name] = (value, entry.read_only)

        names = {}  # id -> the names exposing it
        roots = []
        for name, (value, read_only) in entries.items():
            if value is not None:
                names.setdefault(value._id, []).append(name)
                roots.append((value, not read_only))
        if scope is not None:
            roots.extend(scope.roots())

        objects = {}
        for writable in (True, False):
            stack = [obj for obj, w in roots if w is writable]
            while stack:
                obj = stack.pop()
                if obj._id in objects:
                    continue
                objects[obj._id] = (obj, writable)
                stack.extend(self._children(obj))
        if self.state:
            objects[STATE_NAME] = (self.state, True)

        return Graph(objects=objects, entries=entries, names=names)

    def _unknown(self, target, graph):
        names = [*graph.entries, *([STATE_NAME] if self.state else [])]
        if not names:
            return (
                f"Unknown object {json.dumps(target)}: no object has that name or "
                f"id; object_list() lists the objects."
            )
        return (
            f"Unknown object {json.dumps(target)}. Objects: {', '.join(names)} "
            f"(or an object id); object_list() lists them all."
        )

    def _object(self, target, graph):
        """``(object, writable)`` for a target name or id."""
        if not isinstance(target, str) or not target:
            msg = "`target` must be an object name or id"
            raise ValidationError(msg)
        if target in graph.entries:
            value, _ = graph.entries[target]
            if value is None:
                msg = f"The object exposed as {json.dumps(target)} is currently empty"
                raise NotFoundError(msg)
            found = graph.objects.get(value._id)
            if found is not None:
                return found
        found = graph.objects.get(target)
        if found is not None:
            return found
        raise NotFoundError(self._unknown(target, graph))

    def _resolver(self, scope, read_only):
        """``resolve(value, cls, path)`` for object-typed parameters and
        properties: an id or name of a reachable object of class ``cls``, or of
        one of the classes of a tuple (a union's)."""
        graph = None

        def resolve(value, cls, path):
            nonlocal graph
            if graph is None:
                graph = self._graph(scope)
            found = graph.objects.get(value)
            if found is None and value in graph.entries:
                named = graph.entries[value][0]
                if named is not None:
                    found = graph.objects.get(named._id)
            classes = cls if isinstance(cls, tuple) else (cls,)
            expected = " or ".join(type_name(c) for c in classes)
            if found is None or found[0] is self.state:
                msg = (
                    f"{path}: {json.dumps(value)} is not the id or name of an object "
                    f"agents can reach (an object of type {expected} is expected)"
                )
                raise ValidationError(msg)
            obj, writable = found
            if not isinstance(obj, classes):
                msg = (
                    f"{path}: {json.dumps(value)} has type {self._type(obj)}, "
                    f"not {expected}"
                )
                raise ValidationError(msg)
            if not writable and not read_only:
                msg = (
                    f"{path}: {self._label(obj)} is exposed read-only; only read-only "
                    f"methods can take it"
                )
                raise PermissionError(msg)
            return obj

        return resolve

    def resolve_arguments(
        self, fn, arguments, *, read_only=False, scope=None, label="arguments"
    ):
        """``arguments`` of ``fn``, with the ids or names given for its object-typed
        parameters replaced by the objects. An object must be reachable (or built
        by the batch ``scope``) and of the annotated class, and one reached only
        read-only can be passed to ``read_only`` callables only."""
        return resolve_object_arguments(
            fn, arguments, self._resolver(scope, read_only), label
        )

    # -------------------------------------------------------------------------
    # Replies: what was read, with its objects as references, and the
    # objects read, once each, in a flat table
    # -------------------------------------------------------------------------

    def _reply(
        self,
        value,
        graph,
        depth=1,
        *,
        target=None,
        writable=True,
        properties=None,
        links=False,
        spread=False,
    ):
        """``{"result", "objects"?, "more"?}``: ``value`` with its objects as
        references, and the objects within ``depth`` steps of it read into
        ``objects``, by id, nearest first. A reference is ``{"id"}`` for an object
        that is read, and ``{"id", "type"}`` for one that is not.

        Over the budget, the farthest objects are left out first, since
        object_get reads them again; ``value`` is cut last.

        :param target: the name the agent used for ``value``, used in the calls
            that notes suggest.
        :param writable: whether ``value``, a target object, is writable.
        :param properties: the only properties of ``value`` to read, which
            come back whole.
        :param links: read only the properties holding objects.
        :param spread: ``value``, a dict, gives the reply's own fields in
            place of ``result``.
        """
        reads = self._gather(value, graph, depth, writable, properties)
        order = list(reads)
        requested = set(properties or ())

        def call_target(obj_id):
            return target if target and reads[obj_id].obj is value else obj_id

        # What a call returned that no name reaches: its id works in this reply
        # only. A batch lists its own, since its steps reach them.
        unattached = (
            []
            if spread
            else [
                {"id": obj_id}
                for obj_id, found in reads.items()
                if found.distance == 0
                and found.obj is not self.state
                and graph.objects.get(obj_id, (None,))[0] is not found.obj
            ]
        )

        def build(count):
            read = set(order[:count])
            more = {}
            objects = {}
            for obj_id in order[:count]:
                entry, notes = self._entry(
                    reads[obj_id],
                    graph,
                    reads,
                    read,
                    (call_target(obj_id), depth),
                    links,
                    requested,
                )
                objects[obj_id] = entry
                more.update(notes)
            if count < len(order):
                more["objects"] = (
                    f"{count} of {len(order)} objects read to fit the response "
                    f"budget; object_get(id) reads one"
                )
            result = self._encode(value, graph, reads, read)
            reply = {"result": None if result is _HIDDEN else result}
            if objects:
                reply["objects"] = objects
            if unattached:
                reply["unattached"] = unattached
            if more:
                reply["more"] = more
            return reply

        def finish(reply):
            if spread:
                return {**reply.pop("result"), **reply}
            return reply

        room = self._budget()
        reply = build(len(order))
        if budget.size(reply) <= room:
            return finish(reply)
        # Leave out the farthest objects: the most that fit. One object read
        # for itself stays, and its values are cut instead.
        single = bool(order) and reads[order[0]].obj is value
        low, high = int(single), len(order) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if budget.size(build(middle)) <= room:
                low = middle
            else:
                high = middle - 1
        reply = build(low)
        if budget.size(reply) <= room:
            return finish(reply)
        if single:  # the object read alone is still too big
            return self._fit_entry(
                reply, reads[order[0]], requested, (call_target(order[0]), depth)
            )
        # Then the result, noted under the fields the agent sees
        result = reply["result"] if spread else {"result": reply["result"]}
        rest = budget.size({k: v for k, v in reply.items() if k != "result"})
        result, cuts = budget.shrink(result, room - rest - 200)
        reply["result"] = result if spread else result["result"]
        more = reply.setdefault("more", {})
        for key, note in cuts.items():
            more[key] = f"{note} to fit the response budget"
        return finish(reply)

    def _gather(self, value, graph, depth, writable, properties):
        """``{id: _Read}``: the objects ``value`` holds, when agents can see their type,
        then those reachable within ``depth`` steps, nearest first."""
        reads = {}
        pending = []

        def admit(obj, distance):
            if obj._id in reads or distance >= depth:
                return
            found = graph.objects.get(obj._id)
            if distance == 0:  # what was read: the target, or a call's result
                if obj is not self.state and not is_visible(type(obj)):
                    return
                if obj is value:
                    obj_writable = writable
                else:
                    obj_writable = found[1] if found and found[0] is obj else True
            elif found is None or found[0] is not obj:
                return
            else:
                obj_writable = found[1]
            wanted = properties if obj is value else None
            reads[obj._id] = self._read_object(obj, obj_writable, distance, wanted)
            pending.append(obj._id)

        def visit(raw, distance, capped):
            # A capped value keeps only its first items (see _entry). The
            # objects in the other items are not shown, so they are not read
            limit = budget.MAX_ITEMS if capped else None
            for obj in _objects_within(raw, obj_like, limit):
                admit(obj, distance)

        def obj_like(raw):
            return raw is self.state or is_object(raw)

        visit(value, 0, False)
        requested = set(properties or ())
        index = 0
        while index < len(pending):
            read = reads[pending[index]]
            index += 1
            for name, raw in read.raw.items():
                whole = read.distance == 0 and name in requested
                visit(raw, read.distance + 1, not whole)
        return reads

    def _read_object(self, obj, writable, distance, wanted=None):
        raw, errors = {}, {}
        for prop in self._readable(self._info(obj)).values():
            if wanted is not None and prop.name not in wanted:
                continue
            try:
                raw[prop.name] = self._read(obj, prop)
            except Exception as e:
                errors[prop.name] = error_text(e)
        return _Read(obj, writable, distance, raw, errors)

    def _encode(self, value, graph, reads, read, path="result"):
        """``value`` as JSON: objects as references, those agents cannot
        reach left out (``_HIDDEN``), tuples and sets as arrays. Anything else
        JSON cannot hold raises :class:`NotJSONError`, naming its ``path``."""
        if value is self.state or is_object(value):
            if value._id in read:
                return {"id": value._id}
            found = graph.objects.get(value._id)
            known = reads.get(value._id)
            if (known is not None and known.obj is value) or (
                found is not None and found[0] is value
            ):
                return {"id": value._id, "type": self._type(value)}
            return _HIDDEN
        if isinstance(value, (list, tuple)):
            items = [
                self._encode(v, graph, reads, read, f"{path}[{i}]")
                for i, v in enumerate(value)
            ]
            return [v for v in items if v is not _HIDDEN]
        if isinstance(value, (set, frozenset)):
            items = [
                self._encode(v, graph, reads, read, f"{path}[]")
                for v in _set_items(value)
            ]
            return [v for v in items if v is not _HIDDEN]
        if isinstance(value, dict):
            items = {
                json_key(k, path): self._encode(v, graph, reads, read, f"{path}.{k}")
                for k, v in value.items()
            }
            return {k: v for k, v in items.items() if v is not _HIDDEN}
        if is_json_scalar(value):
            return value
        raise NotJSONError(value, path)

    def _entry(self, found, graph, reads, read, call, links, requested):
        """``(entry, more)``: an object read, as ``objects`` lists it, with its
        values capped unless they were requested. ``call`` is ``(target,
        depth)``, used in the calls that notes suggest."""
        obj = found.obj
        target, depth = call
        values, more, errors = {}, {}, dict(found.errors)
        for name, raw in found.raw.items():
            try:
                rendered = self._encode(raw, graph, reads, read, name)
            except NotJSONError as e:
                errors[name] = f"cannot be sent as JSON: {e}"
                continue
            rendered = None if rendered is _HIDDEN else rendered
            if links and not _holds_references(rendered):
                continue
            if found.distance or name not in requested:
                rendered, note = budget.cap(rendered)
                if note:
                    rest = self._get_call(target, name, depth - found.distance)
                    more[f"{obj._id}.{name}"] = f"{note}; {rest} for all"
            values[name] = rendered
        entry = {"type": self._type(obj)}
        if graph.names.get(obj._id):
            entry["names"] = graph.names[obj._id]
        if values:
            entry["values"] = values
        if errors:
            entry["errors"] = errors
        if not found.writable:
            entry["read_only"] = True
        return entry, more

    def encode_tool_result(self, value):
        """An app tool's result, the way object_get shows it when it holds objects, and
        as is otherwise."""
        if not _holds_objects(value):
            return value
        return self._reply(value, self._graph())

    def _encode_result(self, value, graph):
        """A method's or constructor's result, the way object_get shows it when it holds
        objects. Anything else is returned as is, cut to fit the budget."""
        if _holds_objects(value):
            reply = self._reply(value, graph)
            if reply["result"] is None and not reply.get("objects"):
                return None
            return reply
        return self._fit_result(to_json(value))

    # -------------------------------------------------------------------------
    # Response budget
    # -------------------------------------------------------------------------

    def _budget(self):
        return self._mcp.max_response_tokens * budget.CHARS_PER_TOKEN

    @staticmethod
    def _get_call(target, name, depth=1):
        call = f"object_get({json.dumps(target)}, properties=[{json.dumps(name)}]"
        if depth > 1:
            call += f", depth={depth}"
        return f"{call})"

    def _fit_entry(self, reply, found, requested, call):
        """Cut the largest values of a reply that reads one object, until it fits. Notes
        go in ``reply["more"]``, keyed ``id.property``, and their counts come from the
        values ``found`` read, before they were capped."""
        target, depth = call
        obj_id = found.obj._id
        entry = reply["objects"][obj_id]
        values, more = entry.get("values", {}), reply.setdefault("more", {})
        room = self._budget() - budget.size({**reply, "objects": {}})
        room -= budget.size({obj_id: {**entry, "values": {}}})
        if budget.size(values) > room:
            totals = {
                name: len(raw)
                for name, raw in found.raw.items()
                if isinstance(raw, (str, list, tuple, set, frozenset))
            }
            values, cuts = budget.shrink(values, room, totals)
            for name, note in cuts.items():
                if name in requested:
                    more[f"{obj_id}.{name}"] = f"{note} to fit the response budget"
                else:
                    rest = self._get_call(target, name, depth)
                    more[f"{obj_id}.{name}"] = f"{note}; {rest} alone for more"
            while values and budget.size(values) > room - budget.size(more):
                name = max(values, key=lambda k: budget.size(values[k]))
                del values[name]
                rest = self._get_call(target, name, depth)
                more[f"{obj_id}.{name}"] = (
                    f"left out to fit the response budget; {rest}"
                )
            if values:
                entry["values"] = values
            else:
                entry.pop("values", None)
        return reply

    def _fit_result(self, value):
        """A plain value (a method's result) cut to fit the budget."""
        room = self._budget()
        if budget.size(value) <= room:
            return value
        wrapped, cuts = budget.shrink({"result": value}, room - 120)
        if not cuts:  # nothing in it can be cut
            return value
        return {
            "result": wrapped["result"],
            "more": f"{cuts['result']} to fit the response budget",
        }

    # -------------------------------------------------------------------------
    # Types, as agents see them
    # -------------------------------------------------------------------------

    def _catalog(self, graph):
        """``{type name: TypeInfo}``: the types of the objects, those their
        properties may hold (with visible subclasses), and the visible bases
        they extend."""
        pending = [
            type(obj) for obj, _ in graph.objects.values() if obj is not self.state
        ]
        known, expanded = set(), set()
        while pending:
            cls = pending.pop()
            if cls in known or not is_visible(cls):
                continue
            known.add(cls)
            for prop in type_info(cls).properties.values():
                if prop.reference:
                    for held in object_classes(prop.type_def):
                        if held not in expanded:
                            expanded.add(held)
                            pending.extend(subclasses(held))
        for cls in list(known):
            base = self._base(cls)
            while base is not None and base not in known:
                known.add(base)
                base = self._base(base)
        catalog = {type_name(cls): type_info(cls) for cls in known}
        if self.state:
            catalog[STATE_TYPE] = self.state.info
        return dict(sorted(catalog.items()))

    @staticmethod
    def _base(klass):
        """The nearest visible base of ``klass``, which it can extend."""
        for base in klass.__mro__[1:]:
            if is_visible(base):
                return base
        return None

    def _render(self, info) -> dict:
        """A type in full: what agents may use of it now."""
        permissions = self._mcp.permissions
        entry = {}
        if info.description:
            entry["description"] = info.description
        properties = {}
        for prop in self._readable(info).values():
            item = prop.described()
            writable = prop.writable and permissions.allows(prop.set_requires)
            if not writable:
                item["read_only"] = True
            requires = prop.requires + (prop.set_requires if writable else ())
            if requires:
                item["requires"] = list(dict.fromkeys(requires))
            properties[prop.name] = item
        methods = {}
        for method in info.methods.values():
            if not permissions.allows(method.requires):
                continue
            fn = getattr(info.cls, method.attr)
            item = {"parameters": function_input_schema(fn, ref=reference_schema)}
            if method.description:
                item = {"description": method.description, **item}
            returns = type_to_schema(return_hint(fn), reference_schema)
            if returns and returns != {"type": "null"}:
                item["returns"] = returns
            if method.read_only:
                item["read_only"] = True
            if method.annotations:
                item["annotations"] = dict(method.annotations)
            if method.requires:
                item["requires"] = list(method.requires)
            methods[method.name] = item
        entry["properties"] = properties
        entry["methods"] = methods
        constructor = info.constructor
        if constructor is not None and permissions.allows(constructor.requires):
            item = {"parameters": self._constructor_schema(info)}
            if constructor.description:
                item["description"] = constructor.description
            if constructor.requires:
                item["requires"] = list(constructor.requires)
            entry["constructor"] = item
        if info.constructor_warning and info.cls not in self._warned:
            self._warned.add(info.cls)
            logger.warning(
                "%s has no constructor for agents: %s",
                info.cls.__name__,
                info.constructor_warning,
            )
        return entry

    def _rendered(self, catalog, include_inherited):
        """``{name: entry}``: each type in full, or as what it adds to the
        type it extends."""
        full = {name: self._render(info) for name, info in catalog.items()}
        result = {}
        for name, info in catalog.items():
            entry = full[name]
            base = (
                None if include_inherited or info.cls is None else self._base(info.cls)
            )
            if base is not None:
                base_name = type_name(base)
                if base_name not in full:
                    full[base_name] = self._render(type_info(base))
                entry = _extending(entry, base_name, full[base_name])
            result[name] = entry
        return result

    def _named(self, graph, short=False):
        """``{name: {"type", "read_only"?, "description"?}}`` for the names agents
        start from, in the order they were given. ``type`` is None while a name
        holds nothing, and with ``short`` the description is only its first
        sentence."""
        named = {}
        for name, (value, read_only) in graph.entries.items():
            item = {"type": None if value is None else self._type(value)}
            if read_only:
                item["read_only"] = True
            about = self._entries[name].description
            if about and short:
                about = first_sentence(about)
            if about:
                item["description"] = about
            named[name] = item
        if self.state:
            named[STATE_NAME] = {"type": STATE_TYPE}
        return named

    def describe_class(self, cls):
        """What agents see of ``cls`` now (``server.mcp.describe(cls)``)."""
        if cls is None or cls == STATE_TYPE:
            return self._render(self.state.info)
        info = type_info(cls)
        if not info.visible:
            return None
        return self._render(info)

    # -------------------------------------------------------------------------
    # Writing, calling and building, for the object tools
    # -------------------------------------------------------------------------

    async def _apply_update(self, obj, writable, values, scope=None):
        label = self._label(obj)
        if not writable:
            msg = f"Nothing was applied: {label} is exposed read-only."
            raise PermissionError(msg)

        info, permissions = self._info(obj), self._mcp.permissions
        props = self._readable(info)
        rejected, read_only = [], False
        for name in values:
            prop = props.get(name)
            if prop is None:
                rejected.append(f"{name} (unknown)")
            elif not prop.writable:
                rejected.append(f"{name} (read-only)")
                read_only = True
            elif not permissions.allows(prop.set_requires):
                off = [n for n in prop.set_requires if not permissions.allows((n,))]
                rejected.append(
                    f"{name} (read-only: permission {', '.join(off)} is off)"
                )
                read_only = True
        if rejected:
            writable_names = [
                n
                for n, p in props.items()
                if p.writable and permissions.allows(p.set_requires)
            ]
            msg = (
                f"Nothing was applied. Rejected on {label}: {', '.join(rejected)}. "
                f"Writable: {', '.join(writable_names) or 'none'}"
            )
            # Methods may change what can't be written: point at them
            methods = [
                m.name for m in info.methods.values() if permissions.allows(m.requires)
            ]
            if read_only and methods:
                msg += (
                    f". Methods: {', '.join(methods)}; "
                    f"object_types([{json.dumps(self._type(obj))}]) says what "
                    f"they do."
                )
            raise ValidationError(msg)

        converted, errors = {}, []
        resolve = self._resolver(scope, read_only=False)
        for name, value in values.items():
            prop = props[name]
            try:
                converted[name] = self._written(
                    type(obj), prop, validate(value, prop.schema, name), name, resolve
                )
            except (ValidationError, PermissionError) as e:
                errors.append(str(e))
        if errors:
            msg = f"Nothing was applied: {'; '.join(errors)}"
            raise ValidationError(msg)

        state = self._mcp.server.state
        applied = []
        # Fields and state keys first, then setters, each in the order given.
        # A write that raises (a setter, or a model's synchronous watcher)
        # stops the update
        order = sorted(converted, key=lambda n: props[n].origin == Origin.PROPERTY)
        with state:
            for name in order:
                try:
                    if props[name].origin == Origin.STATE:
                        state[name] = converted[name]
                    else:
                        setattr(obj, name, converted[name])
                except Exception as e:
                    done = f"; applied: {', '.join(applied)}" if applied else ""
                    msg = f"Setting {label}.{name} failed: {error_text(e)}{done}"
                    raise ToolError(msg) from e
                applied.append(name)
        await settle(obj)
        return {"id": obj._id, "updated": list(converted)}

    def _method(self, obj, writable, method, target):
        info = self._info(obj)
        permissions = self._mcp.permissions
        found = info.methods.get(method)
        if found is None:
            type_name = self._type(obj)
            msg = (
                f"{target} (type {type_name}) has no method {json.dumps(method)}; "
                f'object_types(["{type_name}"]) lists its methods.'
            )
            raise NotFoundError(msg)
        if not writable and not found.read_only:
            allowed = [n for n, m in info.methods.items() if m.read_only]
            msg = (
                f"{self._label(obj)} is exposed read-only; only read-only methods can "
                f"be called: {', '.join(allowed) or 'none'}"
            )
            raise PermissionError(msg)
        permissions.require(*found.requires, what=f"{self._type(obj)}.{found.name}")
        return found

    async def _invoke(self, obj, method, args, label, scope=None, writable=True):
        """Call an exposed method: bind, resolve object ids, run, settle, and
        encode what it returns. In a batch (``scope``), the objects it returns
        are reached by the later steps, writable if ``obj`` is."""
        fn = getattr(obj, method.attr)
        schema = function_input_schema(fn, ref=reference_schema)
        try:
            args = bind_arguments(fn, args, schema, label=label)
        except ValidationError as e:
            msg = f"Invalid arguments for {self._type(obj)}.{method.name}: {e}"
            raise ValidationError(msg) from None
        args = self.resolve_arguments(
            fn, args, read_only=method.read_only, scope=scope, label=label
        )
        result = fn(**progress.inject(fn, args))
        if inspect.isawaitable(result):
            result = await result
        await settle(obj)
        if scope is not None:
            scope.returned.extend(
                (found, writable) for found in _objects_within(result, self._is_object)
            )
        try:
            return result, self._encode_result(result, self._graph(scope))
        except NotJSONError as e:
            msg = (
                f"{self._type(obj)}.{method.name} ran, but its result cannot be sent "
                f"as JSON: {e}"
            )
            logger.error(msg)
            raise ToolError(msg) from None

    def _constructor_schema(self, info):
        constructor = info.constructor
        if constructor.attr is not None:
            fn = getattr(info.cls, constructor.attr)
            return function_input_schema(
                fn, skip=(constructor.server,), ref=reference_schema
            )
        properties = {
            prop.name: prop.described()
            for prop in self._readable(info).values()
            if prop.origin == Origin.FIELD and prop.writable
        }
        return {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }

    # -------------------------------------------------------------------------
    # Registration, instructions, audit
    # -------------------------------------------------------------------------

    def _ensure_tools(self):
        """Add the object tools, once an object is exposed."""
        if self._registered:
            return
        self._registered = True
        # The tools are built on this module
        from trame_mcp.tools import register  # noqa: PLC0415

        register(self._mcp, self)

    def instructions(self):
        """The lines the connection instructions give about the objects."""
        try:
            named = self._named(self._graph(), short=True)
        except Exception:
            logger.exception("Listing the objects for the instructions failed")
            return []
        if not named:
            return []

        def label(item):
            text = item["type"] or "empty"
            if item.get("read_only"):
                text += ", read-only"
            if item.get("description"):
                text += f": {item['description']}"
            return text

        items = list(named.items())
        shown = ", ".join(
            f"{name} ({label(item)})" for name, item in items[:MAX_LISTED]
        )
        if len(items) > MAX_LISTED:
            shown += f", and {len(items) - MAX_LISTED} more"
        return [
            f"Objects: {shown}; object_list() lists them, object_types() describes "
            f"their types."
        ]

    def start(self):
        """Called when the server starts: settle the type names, warning about
        collisions. A class defined later is warned about once agents look at types."""
        typeinfo.type_names()

    def audit(self):
        """Log likely exposure mistakes once the app is set up."""
        if not self.exposes_anything():
            return
        try:
            catalog = self._catalog(self._graph())
        except Exception:
            logger.exception("Invalid object exposure")
            return

        permissions = self._mcp.permissions
        for name, info in catalog.items():
            needs = {f"{name}.{m.attr}": m.requires for m in info.methods.values()}
            for prop in info.properties.values():
                needs[f"{name}.{prop.name}"] = prop.requires + prop.set_requires
            if info.constructor is not None:
                needs[f"{name} constructor"] = info.constructor.requires
            for what, requires in needs.items():
                unknown = [n for n in requires if n not in permissions]
                if unknown:
                    logger.warning(
                        "%s requires undeclared permissions %s; it is never offered",
                        what,
                        unknown,
                    )
            for field_name, held in info.hidden_references.items():
                visible = sorted(
                    type_name(k) for t in held for k in subclasses(t) if is_visible(k)
                )
                if visible:
                    logger.warning(
                        "%s.%s holds objects agents see (%s) but is not exposed, so "
                        "they are unreachable through it; expose it, or hide it "
                        "explicitly with mcp=False",
                        name,
                        field_name,
                        ", ".join(visible),
                    )


def _objects_within(value, is_obj, limit=None):
    """The objects in ``value``, at any depth of lists, tuples, sets and dict
    values. ``limit`` keeps the first items of each list, tuple or set, as a
    capped value shows them."""
    if is_obj(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value[:limit]:
            yield from _objects_within(item, is_obj, limit)
    elif isinstance(value, (set, frozenset)):
        for item in _set_items(value)[:limit]:
            yield from _objects_within(item, is_obj, limit)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _objects_within(item, is_obj, limit)


def _set_items(value):
    """The items of a set in the order replies show them, which a capped set
    keeps the first of: objects first, in the order of their ids, then the
    others."""

    def key(item):
        if is_object(item):
            return (0, len(item._id), item._id)
        return (1, 0, str(item))

    return sorted(value, key=key)


def _holds_objects(value):
    return next(_objects_within(value, is_object), None) is not None


# -----------------------------------------------------------------------------
# object_types' index
# -----------------------------------------------------------------------------

# The end of a sentence: a period followed by a capital or the end (so not
# "e.g. a"), or by the paragraph's end
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z`(\"']|\s*$)")
MAX_ABOUT = 200


def first_sentence(text):
    text = " ".join((text or "").split())
    match = _SENTENCE_END.search(text)
    sentence = text[: match.end()] if match else text
    if len(sentence) > MAX_ABOUT:
        sentence = sentence[: MAX_ABOUT - 1] + "…"
    return sentence


def _extending(entry, base_name, base):
    """``entry`` as what it adds to, changes in or drops from ``base``. What it
    lacks is False, including the constructor when it lost the base's."""
    delta = {"extends": base_name}
    if "description" in entry:
        delta["description"] = entry["description"]
    for key in ("properties", "methods"):
        delta[key] = {k: v for k, v in entry[key].items() if base[key].get(k) != v}
        delta[key].update((k, False) for k in base[key] if k not in entry[key])
    if entry.get("constructor") != base.get("constructor"):
        delta["constructor"] = entry.get("constructor", False)
    return delta


# -----------------------------------------------------------------------------
# object_batch's results
# -----------------------------------------------------------------------------


def _is_reference(value) -> bool:
    return isinstance(value, dict) and "id" in value and value.keys() <= {"id", "type"}


def _holds_references(value) -> bool:
    """Whether a rendered value is a reference or a list of them. Those are the
    values an object keeps with ``results: "links"``."""
    if _is_reference(value):
        return True
    return isinstance(value, list) and bool(value) and all(map(_is_reference, value))
