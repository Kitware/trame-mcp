"""``object_batch``: several steps (build an object, call a method, update
properties) in one call, checked before any runs, a later step using what an
earlier one returned.

The steps run through the object layer (:class:`~trame_mcp.objects.ObjectLayer`),
as ``object_call`` and ``object_update`` do. A batch's
:class:`~trame_mcp.objects.BatchScope` holds what its steps named, built and
returned, which later steps reach.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
from typing import Literal

from trame_mcp import progress
from trame_mcp.objects import BatchScope, NotFoundError, settle
from trame_mcp.permissions import PermissionDeniedError
from trame_mcp.schema import (
    ToolError,
    ValidationError,
    bind_arguments,
    error_text,
    is_object,
    validate,
)
from trame_mcp.typeinfo import type_info, type_name, type_names

logger = logging.getLogger(__name__)

__all__ = ["BatchError", "ObjectBatch"]

# A step value starting with it refers to an earlier step ("@name"); doubled,
# it is a literal one ("@@")
REFERENCE = "@"
_ESCAPED_REFERENCE = REFERENCE * 2

BATCH_DESCRIPTION = """\
Run steps in order, in one call: {"new": "<Type>", "args", "as"} builds an \
object; {"call": target, "method", "args", "as"}; {"update": target, "values"}. \
"@name" is the result of the step named so ("@name.prop.0" follows properties \
and indexes, -1 being the last item; "@@" is a literal "@"). Steps are checked before any runs; the \
first failure stops the batch and earlier steps stay applied. Later steps reach \
the objects earlier steps built or returned; those no name reaches once it \
ends are listed in "unattached", and their ids work in this reply only. Objects \
are read as object_get does; with `results` "links", only their references to \
others."""

_STEP_KEYS = {
    "new": ("new", "args", "as"),
    "call": ("call", "method", "args", "as"),
    "update": ("update", "values"),
}

_STEP_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A list index in a reference: digits, negative from the end as in Python
_INDEX = re.compile(r"-?[0-9]+")


class BatchError(ToolError):
    """An ``object_batch`` step failed. The message says which one, why, and what the
    steps before it returned."""


def _names_step(value: str) -> bool:
    """Whether a batch step value refers to an earlier step's result."""
    return value.startswith(REFERENCE) and not value.startswith(_ESCAPED_REFERENCE)


class ObjectBatch:
    """``object_batch``, run through the object layer it serves."""

    def __init__(self, layer):
        self._layer = layer

    @staticmethod
    def _buildable(name):
        """The :class:`TypeInfo` of type ``name`` when agents can build it, else
        None: any visible class with a constructor, whether or not agents reach
        an object of it. Marking a class for agents allows it; ``mcp=False`` or
        ``Cls.mcp_describe(False)`` withdraws it. Only the class named is
        described, so a class elsewhere in the process stays out of it."""
        cls = type_names()[1].get(name)
        if cls is None:
            return None
        info = type_info(cls)
        return info if info.constructor is not None else None

    @staticmethod
    def _buildable_names():
        """The names of the types agents can build, for messages."""
        return sorted(
            name
            for name, cls in list(type_names()[1].items())
            if (declared := cls._mcp_constructor()) is not None and not declared.problem
        )

    @staticmethod
    def _references(value):
        """Every "@..." reference string inside a step value."""
        if isinstance(value, str):
            if _names_step(value):
                yield value
        elif isinstance(value, list):
            for item in value:
                yield from ObjectBatch._references(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from ObjectBatch._references(item)

    def _check_steps(self, steps):
        """Validate every step before any runs, and return the types its new
        steps build, by name."""

        def fail(message):
            msg = f"Nothing was applied: {message}"
            raise ValidationError(msg)

        graph = self._layer._graph()
        constructible = {}
        defined = set()
        built = {}  # "as" name of a new step -> its TypeInfo
        for index, step in enumerate(steps):
            path = f"steps[{index}]"
            step_types = [step_type for step_type in _STEP_KEYS if step_type in step]
            if len(step_types) != 1:
                fail(f"{path}: a step has exactly one of 'new', 'call' or 'update'")
            step_type = step_types[0]
            unexpected = sorted(set(step) - set(_STEP_KEYS[step_type]))
            if unexpected:
                fail(
                    f"{path}: unexpected {unexpected}; {step_type} steps take "
                    f"{list(_STEP_KEYS[step_type])}"
                )
            if not isinstance(step[step_type], str) or not step[step_type]:
                fail(f"{path}.{step_type}: expected a non-empty string")
            if step_type == "call" and (
                not isinstance(step.get("method"), str) or not step["method"]
            ):
                fail(f"{path}: a call step needs 'method'")
            if step_type == "update" and not isinstance(step.get("values"), dict):
                fail(
                    f"{path}: an update step needs 'values', an object of property values"
                )
            if step.get("args") is not None and not isinstance(step["args"], dict):
                fail(f"{path}.args: expected an object")
            if "as" in step:
                name = step["as"]
                if not isinstance(name, str) or not _STEP_NAME.fullmatch(name):
                    fail(
                        f"{path}.as: expected a name of letters, digits and underscores"
                    )
                if name in defined:
                    fail(f"{path}.as: {name!r} already names an earlier step")
            if step_type == "new":
                name = step["new"]
                info = constructible.get(name) or self._buildable(name)
                if info is None:
                    fail(
                        f"{path}: no type {json.dumps(name)} can be built; types with a "
                        f"constructor: {', '.join(self._buildable_names()) or 'none'}"
                    )
                constructible[name] = info
                self._check_permissions(
                    info.constructor.requires, f"{path} (new {name})"
                )
                if "as" in step:
                    built[step["as"]] = info
                checked = [step.get("args")]
            else:
                checked = [step[step_type], step.get("args"), step.get("values")]
                info = self._info_before_run(step[step_type], built, graph)
                if info is not None and step_type == "call":
                    method = info.methods.get(step["method"])
                    if method is not None:
                        what = f"{path} (call {step['method']} on {step[step_type]})"
                        self._check_permissions(method.requires, what)
                if info is not None and step_type == "update":
                    for prop_name in step["values"]:
                        prop = info.properties.get(prop_name)
                        if prop is not None:
                            what = f"{path} (update {prop_name} on {step[step_type]})"
                            self._check_permissions(
                                prop.requires + prop.set_requires, what
                            )
            for reference in self._references(checked):
                if reference[1:].split(".")[0] not in defined:
                    fail(
                        f'{path}: {reference!r} names no earlier step (give that step "as")'
                    )
            if "as" in step:
                defined.add(step["as"])
        return constructible

    def _check_permissions(self, requires, what):
        try:
            self._layer._mcp.permissions.require(*requires, what=what)
        except PermissionDeniedError as e:
            msg = f"Nothing was applied: {e}"
            raise PermissionDeniedError(msg) from None

    def _info_before_run(self, target, built, graph):
        """The type of a step's target when it is known before the batch
        runs: an object reachable now, or "@name" of a new step."""
        if _names_step(target):
            return built.get(target.removeprefix(REFERENCE))
        try:
            obj, _ = self._layer._object(target.removeprefix(REFERENCE), graph)
        except LookupError:
            return None
        return self._layer._info(obj)

    def _follow(self, reference, scope, path):
        """The value an "@name.seg..." reference stands for."""
        name, *segments = reference.removeprefix(REFERENCE).split(".")
        value = scope.names[name]
        walked = f"{REFERENCE}{name}"
        for segment in segments:
            if is_object(value) or value is self._layer.state:
                prop = self._layer._readable(self._layer._info(value)).get(segment)
                if prop is None:
                    msg = (
                        f"{path}: {walked} (type {self._layer._type(value)}) has no "
                        f"property {segment!r}"
                    )
                    raise NotFoundError(msg)
                value = self._layer._read(value, prop)
                if prop.reference:  # as object_get shows it: objects only
                    if isinstance(value, (list, tuple)):
                        value = [
                            v
                            for v in value
                            if not is_object(v) or self._layer._is_object(v)
                        ]
                    elif is_object(value) and not self._layer._is_object(value):
                        value = None
            elif isinstance(value, dict):
                if segment not in value:
                    msg = f"{path}: {walked} has no key {segment!r}"
                    raise NotFoundError(msg)
                value = value[segment]
            elif isinstance(value, (list, tuple)):
                index = int(segment) if _INDEX.fullmatch(segment) else None
                if index is None or not -len(value) <= index < len(value):
                    msg = (
                        f"{path}: {walked} has {len(value)} items, no index {segment!r}"
                    )
                    raise NotFoundError(msg)
                value = value[index]
            else:
                type_name = "null" if value is None else type(value).__name__
                msg = f"{path}: {walked} is {type_name}, which has no {segment!r}"
                raise NotFoundError(msg)
            walked = f"{walked}.{segment}"
        return value

    def _substitute(self, value, scope, path, ids=True):
        """``value`` with its references resolved. With ``ids``, objects become their
        ids, since arguments travel as JSON."""
        if isinstance(value, str):
            if value.startswith(_ESCAPED_REFERENCE):
                return value.removeprefix(REFERENCE)
            if value.startswith(REFERENCE):
                value = self._follow(value, scope, path)
                return self._as_ids(value) if ids else value
            return value
        if isinstance(value, list):
            return [
                self._substitute(v, scope, f"{path}[{i}]", ids)
                for i, v in enumerate(value)
            ]
        if isinstance(value, dict):
            return {
                k: self._substitute(v, scope, f"{path}.{k}", ids)
                for k, v in value.items()
            }
        return value

    def _as_ids(self, value):
        if is_object(value) or value is self._layer.state:
            return value._id
        if isinstance(value, (list, tuple)):
            return [self._as_ids(v) for v in value]
        if isinstance(value, dict):
            return {k: self._as_ids(v) for k, v in value.items()}
        return value

    def _target(self, target, scope, path):
        """``(object, writable)`` for a step's target: a name, an id, or a
        reference to an object."""
        target = self._substitute(target, scope, path, ids=False)
        graph = self._layer._graph(scope)
        if is_object(target) or target is self._layer.state:
            found = graph.objects.get(target._id)
            if found is None or found[0] is not target:
                msg = f"{path}: {self._layer._label(target)} is not reachable"
                raise NotFoundError(msg)
            return found
        if not isinstance(target, str):
            msg = f"{path}: the target is {type(target).__name__}, not an object"
            raise NotFoundError(msg)
        return self._layer._object(target, graph)

    async def _build(self, info, args, scope, label):
        cls, constructor = info.cls, info.constructor
        self._layer._mcp.permissions.require(
            *constructor.requires, what=f"{type_name(cls)} constructor"
        )
        schema = self._layer._constructor_schema(info)
        if constructor.attr is None:
            values = validate(args or {}, schema, label)
            resolve = self._layer._resolver(scope, read_only=False)
            for name, given in values.items():
                values[name] = self._layer._written(
                    cls, info.properties[name], given, f"{label}.{name}", resolve
                )
            instance = cls(self._layer._mcp.server, **values)
        else:
            fn = getattr(cls, constructor.attr)
            args = bind_arguments(fn, args, schema, label=label, positional=(None,))
            args = self._layer.resolve_arguments(fn, args, scope=scope, label=label)
            instance = fn(self._layer._mcp.server, **progress.inject(fn, args))
            if inspect.isawaitable(instance):
                instance = await instance
        if not isinstance(instance, cls):
            msg = (
                f"{cls.__name__}.{constructor.attr} returned an object of type "
                f"{type(instance).__name__}, not {cls.__name__}"
            )
            raise TypeError(msg)
        scope.built[instance._id] = instance
        await settle(instance)
        return instance

    async def _run_step(self, step_type, step, scope, path, constructible):
        """Run one step and return its result, which the step's ``as`` can name."""
        if step_type == "new":
            info = constructible[step["new"]]
            label = f"{path}.args"
            args = self._substitute(step.get("args"), scope, label)
            return await self._build(info, args, scope, label)

        obj, writable = self._target(step[step_type], scope, f"{path}.{step_type}")
        if step_type == "update":
            values = self._substitute(step["values"], scope, f"{path}.values")
            return await self._layer._apply_update(obj, writable, values, scope)
        method = self._layer._method(obj, writable, step["method"], step[step_type])
        args = self._substitute(step.get("args"), scope, f"{path}.args")
        raw, _ = await self._layer._invoke(
            obj, method, args, f"{path}.args", scope, writable
        )
        return raw

    async def run(self, steps: list[dict], results: Literal["links", "full"] = "links"):
        links = results == "links"
        constructible = self._check_steps(steps)
        scope = BatchScope()
        step_results = []
        # Progress counts steps, and a method's own reports count within its step
        reporter = progress.current()
        for index, step in enumerate(steps):
            if index:
                await asyncio.sleep(0)  # a cancel lands between steps
            step_type = next(k for k in _STEP_KEYS if k in step)
            path = f"steps[{index}]"
            try:
                with progress.reporting(progress.batch_step(index, len(steps))):
                    raw = await self._run_step(
                        step_type, step, scope, path, constructible
                    )
            except Exception as e:
                applied = None
                if step_results:
                    applied = self._layer._reply(
                        {"results": step_results},
                        self._layer._graph(scope),
                        links=links,
                        spread=True,
                    )
                failure = _batch_failure(index, step_type, step, e, applied)
                raise BatchError(failure) from e
            step_results.append(raw)
            if "as" in step:
                scope.names[step["as"]] = raw
            if reporter is not None:
                await reporter(index + 1, total=len(steps))
        graph = self._layer._graph()
        unattached = list(
            {
                obj._id: obj
                for obj, _ in scope.roots()
                if graph.objects.get(obj._id, (None,))[0] is not obj
            }.values()
        )
        result = {"results": step_results}
        if unattached:
            result["unattached"] = unattached
        # Objects as they are once every step ran, each read once
        reply = self._layer._reply(
            result, self._layer._graph(scope), links=links, spread=True
        )
        for key in ("results", "unattached"):
            if key in reply.get("more", {}):
                reply["more"][key] += "; run fewer steps per batch"
        return reply


def _batch_failure(index, step_type, step, error, results):
    if not isinstance(error, (ValueError, LookupError, PermissionError)):
        logger.error("object_batch step %d raised", index, exc_info=error)
    reason = error_text(error)
    if step_type == "new":
        what = f"new {step['new']}"
    elif step_type == "call":
        what = f"call {step['method']} on {step['call']}"
    else:
        what = f"update {step['update']}"
    message = f"steps[{index}] ({what}) failed: {reason}"
    if not results:  # the first step: its own error says what it did
        return message
    if not message.endswith("."):
        message += "."
    applied = json.dumps(results)
    if index == 1:
        return f"{message} Step 0 stays applied (no rollback); its result: {applied}"
    return (
        f"{message} Steps 0-{index - 1} stay applied (no rollback); "
        f"their results: {applied}"
    )
