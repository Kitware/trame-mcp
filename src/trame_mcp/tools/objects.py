"""The object tools that work on one object at a time: ``object_list``,
``object_types``, ``object_get``, ``object_update`` and ``object_call``.

They serve every object agents reach, through the object layer
(:class:`~trame_mcp.objects.ObjectLayer`): it says which objects agents reach,
reads and writes them, and shapes the replies. Their descriptions here are what
agents read, and their parameters are the tools' input schemas.
"""

from __future__ import annotations

from typing import Annotated

from trame_mcp import budget, typeinfo
from trame_mcp.objects import NotFoundError, first_sentence
from trame_mcp.typeinfo import type_info

__all__ = ["ObjectTools"]

MAX_DEPTH = 10
# The tools' parameters, as their input schemas say
Target = Annotated[str, "Object name or id"]
Depth = Annotated[int, {"minimum": 1, "maximum": MAX_DEPTH}]
Offset = Annotated[int, {"minimum": 0}]
TypeNames = Annotated[
    list[str] | None,
    'Types ("Viewer") or members ("Viewer.reset")',
]

LIST_DESCRIPTION = """\
List the objects this app names, as {"objects": {name: {"type", "read_only"?, \
"description"?}}}. "description" says what the object is for; "type" is null \
while the name holds nothing. The objects they refer to are reached by id, as \
object_get shows them. When "more" is present, it gives the call that lists \
the next ones."""

TYPES_DESCRIPTION = """\
Describe the types of this app's objects. Without `type_names`, it returns an \
index of the types; with them, types in full ("Viewer") or single members \
("Viewer.set_view_up"). A subclass lists what it adds, under "extends", unless \
`include_inherited`; false marks what it lacks. \
{"object": "T"} is a value holding an object of type T: read as a reference, \
returned by a method as object_get shows it, written by its id."""

GET_DESCRIPTION = """\
Read an object. `target` is an object name or id. \
The reply is {"result", "objects"}: "result" refers to what was read, and \
"objects" holds each object read, by id, once, as {"type", "values"}. A \
reference is {"id"}, and {"id", "type"} for an object not read here. `depth` \
reads objects up to that many references away. `properties` reads only those, \
in full. What is cut short is listed under "more", with the call that reads \
the rest."""

UPDATE_DESCRIPTION = """\
Write properties of an object: `values` maps property names to values \
(objects by id), as object_get reads them. Every value is checked before any \
is applied; if writing one then fails, the error names those already written."""

CALL_DESCRIPTION = """\
Call a method of an object. `args` maps parameter names to values (objects by \
id or name). A result holding objects comes back as object_get shows it. An \
object no name reaches is listed in "unattached": its id works in this reply \
only, so use such a result in a later step of one object_batch."""


class ObjectTools:
    """The tools, as methods of the object layer they serve."""

    def __init__(self, layer):
        self._layer = layer

    def list_objects(self, offset: Offset = 0):
        items = list(self._layer._named(self._layer._graph()).items())
        start = offset
        # As many as fit, one at least, with room for the note
        room = self._layer._budget() - 200
        used, end = budget.size({"objects": {}}), start
        while end < len(items):
            name, item = items[end]
            used += budget.size({name: item})
            if used > room and end > start:
                break
            end += 1
        result = {"objects": dict(items[start:end])}
        if end < len(items):
            result["more"] = {
                "objects": (
                    f"{start + 1}-{end} of {len(items)} listed to fit the response "
                    f"budget; object_list(offset={end}) lists the next ones"
                )
            }
        return result

    def types(self, type_names: TypeNames = None, include_inherited: bool = False):
        graph = self._layer._graph()
        catalog = self._layer._catalog(graph)
        if type_names is None:
            rendered = self._layer._rendered(catalog, include_inherited)
            index = {name: _index_entry(e) for name, e in rendered.items()}
            return self._fit_index({"types": index})

        known = {**typeinfo.type_names()[1], **dict.fromkeys(catalog)}
        wanted, members, unknown = [], [], []
        for raw in dict.fromkeys(type_names):
            if raw in known:
                wanted.append(raw)
            else:
                owner, _, member = raw.rpartition(".")
                if owner in known and member:
                    members.append((owner, member))
                else:
                    unknown.append(raw)

        def info_of(name):
            return catalog.get(name) or type_info(typeinfo.type_names()[1][name])

        found, missing = [], []
        for owner, member in members:
            entry = self._layer._render(info_of(owner))
            section = next(
                (k for k in ("properties", "methods") if member in entry[k]), None
            )
            if section is not None:
                found.append((owner, section, member, entry[section][member]))
            elif member == "constructor" and "constructor" in entry:
                found.append((owner, None, member, entry["constructor"]))
            else:
                missing.append(f"{owner}.{member}")
        # Every name that is wrong, in one reply
        problems = []
        if unknown:
            problems.append(
                f"Unknown types or members: {', '.join(unknown)}. Types: "
                f"{', '.join(catalog)}; object_types() lists them."
            )
        if missing:
            problems.append(
                f"No member {', '.join(missing)}; object_types([type]) lists a "
                f"type's properties and methods."
            )
        if problems:
            raise NotFoundError(" ".join(problems))

        selected = {name: info_of(name) for name in dict.fromkeys(wanted)}
        rendered = (
            self._layer._rendered(selected, include_inherited) if selected else {}
        )
        for owner, section, member, value in found:
            if section is None:
                rendered.setdefault(owner, {})[member] = value
            else:
                rendered.setdefault(owner, {}).setdefault(section, {})[member] = value
        result = {"types": rendered}
        if budget.size(result) > self._layer._budget():
            types, cuts = budget.shrink(rendered, self._layer._budget() - 200)
            result = {"types": types}
            if cuts:
                result["more"] = dict.fromkeys(
                    cuts,
                    "shortened to fit the response budget; describe fewer types per call",
                )
        return result

    def _fit_index(self, result):
        room = self._layer._budget()
        if budget.size(result) <= room:
            return result
        for entry in result["types"].values():
            entry.pop("properties", None)
            entry.pop("methods", None)
        note = (
            'member names left out to fit the response budget; object_types(["Type"]) '
            "for a type's members"
        )
        if budget.size(result) > room:
            types = list(result["types"].items())
            keep = len(types)
            while keep > 1 and budget.size(dict(types[:keep])) > room - 200:
                keep //= 2
            result["types"] = dict(types[:keep])
            note = (
                f"{keep} of {len(types)} types shown, member names left out, to fit "
                f'the response budget; object_types(["Type"]) for one type'
            )
        result["more"] = {"types": note}
        return result

    def get(
        self, target: Target, properties: list[str] | None = None, depth: Depth = 1
    ):
        graph = self._layer._graph()
        value, writable = self._layer._object(target, graph)
        if properties is not None:
            visible = list(self._layer._readable(self._layer._info(value)))
            unknown = [p for p in properties if p not in visible]
            if unknown:
                msg = (
                    f"{self._layer._label(value)} has no properties {unknown}; its properties: "
                    f"{', '.join(visible)}"
                )
                raise NotFoundError(msg)
        return self._layer._reply(
            value,
            graph,
            depth,
            target=target,
            writable=writable,
            properties=properties,
        )

    async def update(self, target: Target, values: dict):
        obj, writable = self._layer._object(target, self._layer._graph())
        return await self._layer._apply_update(obj, writable, values)

    async def call(self, target: Target, method: str, args: dict | None = None):
        # object_call skips the protocol's lock: the method's own concurrent
        # option decides, so it is looked up first, then again under the
        # lock, where the objects are as earlier calls left them.
        obj, writable = self._layer._object(target, self._layer._graph())
        found = self._layer._method(obj, writable, method, target)
        async with self._layer._mcp.protocol.locked(found.concurrent):
            obj, writable = self._layer._object(target, self._layer._graph())
            found = self._layer._method(obj, writable, method, target)
            _, encoded = await self._layer._invoke(obj, found, args, "args")
        return encoded


def _index_entry(entry):
    """A type as the index lists it: what it extends, the first sentence of its
    description, its own property and method names, those of its base that it
    lacks, and its constructor (False when it lost the base's)."""
    index, lacks = {}, []
    about = first_sentence(entry.get("description"))
    if about:
        index["about"] = about
    for key in ("properties", "methods"):
        names = [k for k, v in entry.get(key, {}).items() if v is not False]
        lacks.extend(k for k, v in entry.get(key, {}).items() if v is False)
        if names:
            index[key] = names
    if lacks:
        index["lacks"] = lacks
    if "constructor" in entry:
        index["constructor"] = entry["constructor"] is not False
    if "extends" in entry:
        index["extends"] = entry["extends"]
    return index
