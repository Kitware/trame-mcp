"""Keeping replies small: values nobody asked for are capped, and every
reply stays within ``mcp.max_response_tokens``.

Whatever is cut short says so in a ``more`` entry, which names the call that
returns the rest when there is one.
"""

from __future__ import annotations

import json

__all__ = [
    "CHARS_PER_TOKEN",
    "MAX_ITEMS",
    "MAX_STRING",
    "SHORTENED",
    "cap",
    "shrink",
    "size",
]

# The note on a value cut without a more precise one
SHORTENED = "shortened"

# A rough estimate, good enough to stay under clients' limits
CHARS_PER_TOKEN = 4
# Unrequested values: longer lists and strings are cut
MAX_ITEMS = 20
MAX_STRING = 400
# Below this, a string is not worth cutting to fit the budget
MIN_STRING = 40


def size(value) -> int:
    """The length of ``value`` as the compact JSON text a reply carries."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


def _cut_string(text, length):
    return text[: max(1, length - 1)] + "…"


def cap(value):
    """``(value, note)``: ``value`` with its lists cut to ``MAX_ITEMS`` and
    its strings to ``MAX_STRING`` characters, at any depth. ``note`` says
    what was cut (None when nothing was)."""
    cut = []

    def visit(v, top):
        if isinstance(v, str):
            if len(v) > MAX_STRING:
                cut.append(f"{MAX_STRING} of {len(v)} characters shown" if top else "")
                return _cut_string(v, MAX_STRING)
            return v
        if isinstance(v, list):
            items = v
            if len(v) > MAX_ITEMS:
                cut.append(f"{MAX_ITEMS} of {len(v)} items shown" if top else "")
                items = v[:MAX_ITEMS]
            return [visit(i, False) for i in items]
        if isinstance(v, dict):
            return {k: visit(i, False) for k, i in v.items()}
        return v

    result = visit(value, True)
    if not cut:
        return result, None
    notes = [c for c in cut if c]
    return result, notes[0] if notes else SHORTENED


def _can_cut(v):
    """Whether :func:`_cut` can make ``v`` smaller."""
    if isinstance(v, str):
        return len(v) > MIN_STRING
    if isinstance(v, (list, dict)):
        if len(v) != 1:
            return len(v) > 1
        (only,) = v.values() if isinstance(v, dict) else v
        return _can_cut(only)
    return False


def _cut(v):
    """``v``, which :func:`_can_cut`, one step smaller. A string loses half
    its characters. A list loses half its items, unless one item holds most
    of it: that item is cut instead. A dict keeps its keys while its values
    can be cut, and loses half its keys after that."""
    if isinstance(v, str):
        return _cut_string(v, len(v) // 2)
    if isinstance(v, list):
        sizes = [size(item) for item in v]
        big = max(range(len(v)), key=sizes.__getitem__)
        if len(v) == 1 or (sizes[big] * 2 > sum(sizes) and _can_cut(v[big])):
            return [*v[:big], _cut(v[big]), *v[big + 1 :]]
        return v[: len(v) // 2]
    cut, keys = _cut_values(v)
    if keys:
        return cut
    return dict(list(v.items())[: len(v) // 2])


def _cut_values(d):
    """``(d, keys)``: ``d`` with its largest values that can be cut, cut one
    step, and the keys of those values (none when no value can be cut). The
    values at least half the size of the largest are cut together, so that
    many values of a size take few steps."""
    sizes = {key: size(value) for key, value in d.items() if _can_cut(value)}
    if not sizes:
        return d, []
    largest = max(sizes.values())
    keys = {key for key, length in sizes.items() if length * 2 >= largest}
    return {key: _cut(v) if key in keys else v for key, v in d.items()}, keys


def shrink(value, budget, totals=None):
    """``(value, cuts)``: ``value`` (a dict) with its largest values cut until
    its JSON fits in ``budget`` characters, or nothing is left to cut. Values
    are cut before keys are left out, at every depth; ``value``'s own keys
    always stay. ``cuts`` maps each top-level key cut into to a note, and is
    empty when nothing was cut. ``totals`` gives the full length of top-level
    values already cut (by ``cap``), for the notes."""
    value = json.loads(json.dumps(value))  # a copy we may cut
    totals = totals or {}
    lengths = {
        key: len(item)
        for key, item in value.items()
        if isinstance(item, (str, list, dict))
    }
    cut = set()
    while size(value) > budget:
        value, keys = _cut_values(value)
        if not keys:
            break
        cut.update(keys)
    cuts = {}
    for key in (key for key in value if key in cut):
        node = value[key]
        total = totals.get(key, lengths.get(key))
        if not isinstance(node, (str, list, dict)) or len(node) == lengths[key]:
            cuts[key] = SHORTENED  # cut inside
        elif isinstance(node, str):
            cuts[key] = f"{len(node) - 1} of {total} characters shown"
        elif isinstance(node, list):
            cuts[key] = f"{len(node)} of {total} items shown"
        else:
            cuts[key] = f"{len(node)} of {total} keys shown"
    return value, cuts
