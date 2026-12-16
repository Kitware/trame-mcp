"""The object tools: six tools that serve every object agents reach
(:mod:`trame_mcp.objects`), so that the tool list never changes as objects
come and go.

:mod:`~trame_mcp.tools.objects` has the tools that work on one object at a
time (``object_list``, ``object_types``, ``object_get``, ``object_update``,
``object_call``), and :mod:`~trame_mcp.tools.batch` the one that runs several
steps in one call (``object_batch``). They are added to ``server.mcp`` once the
application exposes an object.
"""

from __future__ import annotations

from trame_mcp.protocol import READ_ONLY_HINT
from trame_mcp.tools.batch import BATCH_DESCRIPTION, ObjectBatch
from trame_mcp.tools.objects import (
    CALL_DESCRIPTION,
    GET_DESCRIPTION,
    LIST_DESCRIPTION,
    TYPES_DESCRIPTION,
    UPDATE_DESCRIPTION,
    ObjectTools,
)

__all__ = ["OBJECT_TOOLS", "register"]

OBJECT_TOOLS = (
    "object_list",
    "object_types",
    "object_get",
    "object_update",
    "object_call",
    "object_batch",
)


def register(mcp, layer):
    """Add the object tools to ``mcp``: they serve the objects of ``layer``, its
    :class:`~trame_mcp.objects.ObjectLayer`. Their input schemas come from the
    signatures of the methods serving them."""
    tools, batch = ObjectTools(layer), ObjectBatch(layer)
    add = mcp._add_builtin_tool
    read = {READ_ONLY_HINT: True}
    add(tools.list_objects, "object_list", LIST_DESCRIPTION, read)
    add(tools.types, "object_types", TYPES_DESCRIPTION, read)
    add(tools.get, "object_get", GET_DESCRIPTION, read)
    add(tools.update, "object_update", UPDATE_DESCRIPTION, {"idempotentHint": True})
    # call() takes the lock itself, so that each method's option decides
    add(tools.call, "object_call", CALL_DESCRIPTION, concurrent=True)
    # The whole batch holds the call lock, once
    add(batch.run, "object_batch", BATCH_DESCRIPTION)
