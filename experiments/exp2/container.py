"""Single-code Tanec v0.5 containers for the Promenade experiment.

The registry leaves two formats open. Here a document ID is a raw SHA-256
digest, and metadata uses the proposed 2-byte ID / 4-byte length TLV with
item 0x0001 for a UTF-8 title, matching the discovery title ID in §4.
"""

from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from secrets import randbits
from struct import Struct
import sys
from typing import NamedTuple

if __package__:
    from ..exp1.tanec_core import crc32c
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp1"))
    from tanec_core import crc32c


CHUNK_VERSION = 0x5451
GENERIC_FILE = 0x0202
METADATA = 0x0005
PROGRAM = 0x0001
PLAY = 0x01
END = 0x00

_CATALOG = 0x0001
_DOCUMENT_ID = 0x0002
_TITLE = 0x0001
_MAGIC = b"TNCE"
_FORMAT_MASK = 0x3FFF
_REQUIRED = 0x8000
_CHUNK = Struct(">HQHHIH")
_TLV = Struct(">HI")
_FOOTER = Struct(">II4s")
_CATALOG_ENTRY = Struct(">HII")
_PROGRAM_VERSION = 1
_DOCUMENT_ID_SIZE = sha256().digest_size


class ContainerError(ValueError):
    """An invalid or unsupported container."""


class Segment(NamedTuple):
    type_id: int
    body: bytes


class Instruction(NamedTuple):
    opcode: int
    segment_number: int | None = None


def _tlv(type_id: int, body: bytes) -> bytes:
    return _TLV.pack(type_id, len(body)) + body


def _file_field(value: str) -> bytes:
    encoded = value.encode("utf-8")
    if len(encoded) > 0xFFFF:
        raise ContainerError("generic file field exceeds 65535 bytes")
    return len(encoded).to_bytes(2, "big") + encoded


def build_container(file_data: bytes, *, filename: str, mime_type: str, title: str) -> bytes:
    """Build one physical payload with a file, a title, and PLAY 0 / END."""
    file_body = _file_field(mime_type) + _file_field(filename) + file_data
    metadata = _tlv(_TITLE, title.encode("utf-8"))
    program = bytes((_PROGRAM_VERSION, PLAY, 2, 0, 0, END, 0))
    segments = _tlv(GENERIC_FILE, file_body) + _tlv(METADATA, metadata) + _tlv(PROGRAM, program)
    # This document has one trailer item. The digest covers all three segments.
    trailer = _tlv(_DOCUMENT_ID, sha256(segments).digest())
    content = segments + trailer
    offset = len(segments)
    stream_length = len(content) + _FOOTER.size
    if stream_length > 0xFFFF:
        raise ContainerError("container stream exceeds the single-code chunk length limit")
    checksum = crc32c(content + _FOOTER.pack(offset, 0, _MAGIC))
    stream = content + _FOOTER.pack(offset, checksum, _MAGIC)
    return _CHUNK.pack(CHUNK_VERSION, randbits(64), 1, 1, stream_length, stream_length) + stream


def _decode_utf8(data: bytes, label: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContainerError(f"invalid UTF-8 in {label}") from exc


def parse_file_segment(body: bytes) -> tuple[str, str, bytes]:
    """Return the MIME type, candidate filename, and original file bytes."""
    fields = []
    pos = 0
    for label in ("MIME type", "filename"):
        if pos + 2 > len(body):
            raise ContainerError(f"truncated generic file {label} length")
        size = int.from_bytes(body[pos:pos + 2], "big")
        pos += 2
        if pos + size > len(body):
            raise ContainerError(f"truncated generic file {label}")
        fields.append(_decode_utf8(body[pos:pos + size], label))
        pos += size
    return fields[0], fields[1], body[pos:]


def _entries(
    data: bytes, start: int, end: int, label: str, limit: int
) -> Iterator[tuple[int, int, bytes]]:
    count = 0
    while start < end:
        if count == limit:
            raise ContainerError(f"too many {label} entries")
        if start + _TLV.size > end:
            raise ContainerError(f"truncated {label} header")
        type_id, size = _TLV.unpack_from(data, start)
        body_start = start + _TLV.size
        next_entry = body_start + size
        if next_entry > end:
            raise ContainerError(f"truncated {label} body")
        yield start, type_id, data[body_start:next_entry]
        count += 1
        start = next_entry


def _parse_program(body: bytes, segment_count: int) -> list[Instruction]:
    if not body or body[0] != _PROGRAM_VERSION:
        raise ContainerError("unsupported or missing program version")
    program = []
    pos = 1
    for _ in range(256):
        if pos == len(body):
            raise ContainerError("program is missing END")
        if pos + 2 > len(body):
            raise ContainerError("truncated program instruction header")
        opcode, arg_length = body[pos:pos + 2]
        arg_start = pos + 2
        pos = arg_start + arg_length
        if pos > len(body):
            raise ContainerError("truncated program instruction arguments")
        instruction = opcode & 0x7F
        if instruction == END:
            if arg_length or pos != len(body):
                raise ContainerError("invalid END instruction")
            program.append(Instruction(END))
            return program
        if instruction == PLAY:
            if arg_length != 2:
                raise ContainerError("invalid PLAY argument length")
            segment_number = int.from_bytes(body[arg_start:pos], "big")
            if segment_number >= segment_count:
                raise ContainerError("PLAY segment number is out of range")
            program.append(Instruction(PLAY, segment_number))
        elif opcode & 0x80 or instruction <= 0x06:
            raise ContainerError(f"unsupported program opcode 0x{opcode:02x}")
    raise ContainerError("program exceeds 256 instructions")


def parse_container(payload: bytes) -> tuple[list[Segment], list[Instruction]]:
    """Verify a single-code payload and return raw segments and parsed instructions."""
    if len(payload) < _CHUNK.size:
        raise ContainerError("truncated chunk header")
    version, _, number, total, stream_length, chunk_length = _CHUNK.unpack_from(payload)
    if version != CHUNK_VERSION:
        raise ContainerError("unsupported chunk identifier or version")
    if total != 1 or number != 1:
        raise ContainerError("single-code chunk requires number and total count of 1")
    stream = payload[_CHUNK.size:]
    if chunk_length != len(stream):
        raise ContainerError("chunk length does not match payload")
    if stream_length != chunk_length:
        raise ContainerError("stream length does not match single chunk length")
    footer_start = len(stream) - _FOOTER.size
    if footer_start < 0:
        raise ContainerError("truncated footer")
    trailer_start, checksum, magic = _FOOTER.unpack_from(stream, footer_start)
    if magic != _MAGIC:
        raise ContainerError("bad footer magic, expected TNCE")
    if crc32c(stream[:footer_start] + _FOOTER.pack(trailer_start, 0, magic)) != checksum:
        raise ContainerError("whole-document CRC-32C mismatch")
    if trailer_start > footer_start:
        raise ContainerError("trailer offset is outside the stream body")

    entries = list(_entries(stream, 0, trailer_start, "segment", 1024))
    catalog = b"".join(_CATALOG_ENTRY.pack(kind, offset, len(body)) for offset, kind, body in entries)
    document_id = None
    catalog_found = False
    for offset, kind, body in _entries(stream, trailer_start, footer_start, "trailer", 256):
        format_id = kind & _FORMAT_MASK
        if format_id == _CATALOG:
            if catalog_found or body != catalog:
                raise ContainerError("segment catalog does not match the stream or is duplicated")
            catalog_found = True
        elif format_id == _DOCUMENT_ID:
            if document_id is not None:
                raise ContainerError("duplicate document ID")
            if len(body) != _DOCUMENT_ID_SIZE:
                raise ContainerError("document ID must be a 32-byte SHA-256 digest")
            document_id = offset, body
        elif kind & _REQUIRED:
            raise ContainerError(f"unsupported required trailer item 0x{kind:04x}")
    if document_id is not None:
        offset, digest = document_id
        item_end = offset + _TLV.size + len(digest)
        hashed = stream[:offset] + stream[item_end:footer_start]
        if sha256(hashed).digest() != digest:
            raise ContainerError("document ID mismatch")

    segments = []
    program = []
    for _, kind, body in entries:
        format_id = kind & _FORMAT_MASK
        if format_id == GENERIC_FILE:
            parse_file_segment(body)
        elif format_id == METADATA:
            for _, item, value in _entries(body, 0, len(body), "metadata", len(body)):
                if item == _TITLE:
                    _decode_utf8(value, "metadata title")
        elif format_id == PROGRAM:
            if program:
                raise ContainerError("multiple program segments")
            program = _parse_program(body, len(entries))
        elif kind & _REQUIRED:
            raise ContainerError(f"unsupported required segment 0x{kind:04x}")
        segments.append(Segment(kind, body))
    return segments, program
