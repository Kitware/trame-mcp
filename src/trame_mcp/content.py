"""Coercion of Python return values into MCP content: tool results, resource
contents and prompt messages."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
from pathlib import Path

__all__ = [
    "Blocks",
    "Image",
    "NotJSONError",
    "is_json_scalar",
    "json_key",
    "to_json",
    "to_prompt_messages",
    "to_resource_contents",
    "to_tool_result",
]


class Image:
    """An image that a tool returns.

    .. code-block:: python

        @server.mcp.tool
        def screenshot() -> Image:
            return Image(png_bytes, mime_type="image/png")
    """

    def __init__(self, data: bytes, mime_type: str = "image/png"):
        self.data = data
        self.mime_type = mime_type

    @classmethod
    def from_file(cls, path, mime_type=None):
        """The image in the file at ``path``. Its type is guessed from the file's
        extension unless ``mime_type`` gives it, and is ``image/png`` when the
        extension names no image type."""
        path = Path(path)
        if mime_type is None:
            mime_type = _image_type(path.name)
        return cls(path.read_bytes(), mime_type=mime_type)

    def to_content(self):
        return {
            "type": "image",
            "data": base64.b64encode(self.data).decode("ascii"),
            "mimeType": self.mime_type,
        }


class Blocks:
    """Several content blocks that a tool returns, in order: a string is a text
    block, an :class:`Image` an image block, and anything else a text block
    holding its JSON. A list is always sent as JSON, so this is how a tool
    returns several blocks.

    .. code-block:: python

        @server.mcp.tool
        def screenshot() -> Blocks:
            return Blocks(Image(png_bytes), "The front view")
    """

    def __init__(self, *items):
        self.items = items


# The image types models accept, known whatever the platform's mimetypes table
# holds (Python before 3.13 has no .webp)
_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def _image_type(file_name):
    known = _IMAGE_TYPES.get(Path(file_name).suffix.lower())
    if known is not None:
        return known
    guessed, _ = mimetypes.guess_type(file_name)
    if guessed is not None and guessed.startswith("image/"):
        return guessed
    return "image/png"


class NotJSONError(TypeError):
    """A value that agents cannot be sent, at ``path`` in what was returned.

    Agents get JSON values only, as trame's clients get only what msgpack
    holds: the application converts anything else itself, or declares how
    (a model field's ``FieldEncoder``). Tuples and sets are sent as arrays,
    as the schemas of their types say."""

    def __init__(self, value, path):
        self.path = path
        if isinstance(value, float):  # NaN or infinity
            message = f"{value} at {path} (JSON has no NaN or infinity)"
        else:
            message = f"{type(value).__name__} at {path}"
        if isinstance(value, Image):
            message += " (an Image is returned alone, or in Blocks)"
        elif isinstance(value, Blocks):
            message += " (Blocks are returned alone)"
        super().__init__(message)


def is_json_scalar(value):
    """Whether ``value`` is a JSON null, string, number or boolean. NaN and
    infinity are not: JSON cannot write them, and parsers such as
    JavaScript's refuse the whole message that holds one."""
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int))


def json_key(key, path):
    """``key`` as a JSON object key, as ``json`` writes it."""
    if isinstance(key, str):
        return key
    if key is None or isinstance(key, (int, float)):
        return json.dumps(key)  # as JSON writes it: 1 -> "1", True -> "true"
    raise NotJSONError(key, f"{path} (a key)")


def to_json(value, path="result"):
    """``value`` as JSON values, with its tuples and sets as arrays. Raises
    :class:`NotJSONError` for anything else JSON cannot hold."""
    if is_json_scalar(value):
        return value
    if isinstance(value, (list, tuple)):
        return [to_json(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, (set, frozenset)):
        return sorted((to_json(item, f"{path}[]") for item in value), key=str)
    if isinstance(value, dict):
        return {
            json_key(key, path): to_json(item, f"{path}.{key}")
            for key, item in value.items()
        }
    raise NotJSONError(value, path)


def _json_text(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _block(value, path):
    """``value`` as one content block: a string as text, an image as an image,
    anything else as its JSON text."""
    if isinstance(value, Image):
        return value.to_content()
    if isinstance(value, str):
        return {"type": "text", "text": value}
    return {"type": "text", "text": _json_text(to_json(value, path))}


def to_tool_result(value, structured=False) -> dict:
    """Convert a tool's return value into an MCP ``tools/call`` result.

    A string is one text block, an :class:`Image` one image block, and
    :class:`Blocks` one block per item. Anything else, lists included, becomes
    compact JSON text. That includes None, which becomes ``null`` rather than
    an empty reply that would leave the agent guessing. With ``structured``, a
    dict is also sent as ``structuredContent``. Clients that show both then put
    the same value in the agent's context twice (see
    ``MCP.structured_content``). A value JSON cannot hold raises
    :class:`NotJSONError`."""
    if isinstance(value, Blocks):
        return {
            "content": [
                _block(item, f"result[{index}]")
                for index, item in enumerate(value.items)
            ]
        }
    if isinstance(value, (Image, str)):
        return {"content": [_block(value, "result")]}

    value = to_json(value)
    result = {"content": [{"type": "text", "text": _json_text(value)}]}
    if structured and isinstance(value, dict):
        result["structuredContent"] = value
    return result


def to_error_result(message: str) -> dict:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def to_resource_contents(uri, value, mime_type=None) -> dict:
    """Convert a resource's return value into an MCP ``resources/read`` result:
    bytes as a base64 blob, a string as text, anything else as JSON text. Its
    MIME type is ``mime_type``, or else what it was sent as (bytes, text or
    JSON). A value JSON cannot hold raises :class:`NotJSONError`."""
    if isinstance(value, bytes):
        content = {
            "uri": uri,
            "mimeType": mime_type or "application/octet-stream",
            "blob": base64.b64encode(value).decode("ascii"),
        }
    elif isinstance(value, str):
        content = {"uri": uri, "mimeType": mime_type or "text/plain", "text": value}
    else:
        content = {
            "uri": uri,
            "mimeType": mime_type or "application/json",
            "text": _json_text(to_json(value)),
        }
    return {"contents": [content]}


def to_prompt_messages(value) -> list:
    """Convert a prompt's return value into its MCP messages: a string is one
    user message, anything else is already the list of messages. A value JSON
    cannot hold raises :class:`NotJSONError`."""
    if isinstance(value, str):
        return [{"role": "user", "content": {"type": "text", "text": value}}]
    return to_json(value)
