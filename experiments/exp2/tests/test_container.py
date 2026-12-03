from hashlib import sha256
from struct import pack, unpack

import pytest

from experiments.exp1.tanec_core import crc32c
from experiments.exp2 import container


MIDI = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60"
TITLE = "Promenade - Pictures at an Exhibition"


@pytest.fixture
def payload():
    return container.build_container(
        MIDI, filename="promenade.mid", mime_type="audio/midi", title=TITLE
    )


def _refresh_crc(payload):
    # The final eight bytes are the CRC followed by TNCE. The chunk is excluded.
    payload[-8:-4] = bytes(4)
    payload[-8:-4] = pack(">I", crc32c(payload[20:]))


def test_round_trip(payload):
    version, _, number, total, stream_length, chunk_length = unpack(">HQHHIH", payload[:20])
    assert (version, number, total) == (0x5451, 1, 1)
    assert stream_length == chunk_length == len(payload) - 20
    stream = payload[20:]
    trailer_offset, checksum, magic = unpack(">II4s", stream[-12:])
    assert magic == b"TNCE"
    assert checksum == crc32c(stream[:-8] + bytes(4) + magic)
    assert stream[trailer_offset:-12] == pack(">HI", 0x0002, 32) + sha256(stream[:trailer_offset]).digest()

    segments, program = container.parse_container(payload)
    assert [segment.type_id for segment in segments] == [0x0202, 0x0005, 0x0001]
    assert segments[0].body == b"\x00\x0aaudio/midi\x00\x0dpromenade.mid" + MIDI
    assert container.parse_file_segment(segments[0].body) == ("audio/midi", "promenade.mid", MIDI)
    title = TITLE.encode("utf-8")
    assert segments[1].body == pack(">HI", 0x0001, len(title)) + title
    assert segments[2].body == b"\x01\x01\x02\x00\x00\x00\x00"
    assert program == [(container.PLAY, 0), (container.END, None)]


def test_crc_tamper_detection(payload):
    damaged = bytearray(payload)
    damaged[20 + 6] ^= 1
    with pytest.raises(container.ContainerError, match="CRC-32C mismatch"):
        container.parse_container(bytes(damaged))


def test_bad_magic(payload):
    damaged = bytearray(payload)
    damaged[-1] ^= 1
    _refresh_crc(damaged)
    with pytest.raises(container.ContainerError, match="bad footer magic"):
        container.parse_container(bytes(damaged))


def test_document_id_covers_trailer_items_on_both_sides(payload):
    trailer_offset = unpack(">I", payload[-12:-8])[0]
    segments = payload[20:20 + trailer_offset]
    before = pack(">HI", 0x3F01, 1) + b"A"
    after = pack(">HI", 0x3F02, 1) + b"B"
    digest = sha256(segments + before + after).digest()
    stream = segments + before + pack(">HI", 0x0002, 32) + digest + after + payload[-12:]
    updated = bytearray(payload[:14] + pack(">IH", len(stream), len(stream)) + stream)
    _refresh_crc(updated)
    assert container.parse_container(bytes(updated)) == container.parse_container(payload)

    updated[-13] ^= 1
    _refresh_crc(updated)
    with pytest.raises(container.ContainerError, match="document ID mismatch"):
        container.parse_container(bytes(updated))


@pytest.mark.parametrize(("offset", "message"), [
    (0, "chunk identifier or version"),
    (11, "number and total count"),
    (13, "number and total count"),
    (17, "stream length"),
    (19, "chunk length"),
])
def test_bad_chunk_header(payload, offset, message):
    damaged = bytearray(payload)
    damaged[offset] ^= 1
    with pytest.raises(container.ContainerError, match=message):
        container.parse_container(bytes(damaged))
