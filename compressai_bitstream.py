"""Stable binary serialization helpers for CompressAI entropy streams."""

from __future__ import annotations

import json
import struct
from typing import Any


SERIALIZATION_MAGIC = b"CAI1"


def _replace_bytes_with_indices(obj: Any, streams: list[bytes]) -> Any:
    if isinstance(obj, (bytes, bytearray)):
        index = len(streams)
        streams.append(bytes(obj))
        return {"__bytes_index__": index}
    if isinstance(obj, list):
        return [_replace_bytes_with_indices(item, streams) for item in obj]
    if isinstance(obj, tuple):
        return {"__tuple__": [_replace_bytes_with_indices(item, streams) for item in obj]}
    raise TypeError(f"Nepodržan tip u CompressAI strings strukturi: {type(obj)}")


def _restore_bytes_from_indices(obj: Any, streams: list[bytes]) -> Any:
    if isinstance(obj, dict) and "__bytes_index__" in obj:
        return streams[obj["__bytes_index__"]]
    if isinstance(obj, dict) and "__tuple__" in obj:
        return tuple(_restore_bytes_from_indices(item, streams) for item in obj["__tuple__"])
    if isinstance(obj, list):
        return [_restore_bytes_from_indices(item, streams) for item in obj]
    raise TypeError(f"Nepodržana struktura pri deserijalizaciji: {type(obj)}")


def serialize_compressai_bitstream(
    compressed: dict[str, Any], codec_name: str, quality: int
) -> bytes:
    streams: list[bytes] = []
    structure = _replace_bytes_with_indices(compressed["strings"], streams)
    header = {
        "codec_name": codec_name,
        "quality": quality,
        "shape": list(compressed["shape"]),
        "strings_structure": structure,
        "stream_lengths": [len(stream) for stream in streams],
        "num_streams": len(streams),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return (
        SERIALIZATION_MAGIC
        + struct.pack(">Q", len(header_bytes))
        + header_bytes
        + b"".join(streams)
    )


def deserialize_compressai_bitstream(data: bytes) -> dict[str, Any]:
    if len(data) < 12:
        raise ValueError("Bitstream je prekratak.")
    if data[:4] != SERIALIZATION_MAGIC:
        raise ValueError("Neispravan magic header. Bitstream nije CAI1 format.")

    header_len = struct.unpack(">Q", data[4:12])[0]
    header_end = 12 + header_len
    if header_end > len(data):
        raise ValueError("Header izlazi izvan granica bitstreama.")

    header = json.loads(data[12:header_end].decode("utf-8"))
    body = data[header_end:]
    streams: list[bytes] = []
    offset = 0
    for length in header["stream_lengths"]:
        end = offset + length
        if end > len(body):
            raise ValueError("Stream izlazi izvan granica bitstreama.")
        streams.append(body[offset:end])
        offset = end
    if offset != len(body):
        raise ValueError("Bitstream sadrži višak bajtova nakon streamova.")

    return {
        "strings": _restore_bytes_from_indices(header["strings_structure"], streams),
        "shape": tuple(header["shape"]),
        "codec_name": header["codec_name"],
        "quality": header["quality"],
    }
