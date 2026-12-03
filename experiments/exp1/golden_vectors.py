"""Regenerate the fixture with python -m experiments.exp1.golden_vectors."""

import json
from pathlib import Path

from .tanec_core import (
    BLOCK_LIMIT,
    DEFAULT_BLOCK_COLS,
    _colex_unrank,
    crc32c,
    encode_payload,
    pack_bytes,
    unrank_block,
)


def _blocks_hex(blocks: list[int]) -> list[str]:
    return [f"{block:015x}" for block in blocks]


def build_vectors() -> dict:
    ranks = [0, 1, BLOCK_LIMIT - 1, 0x123456789ABCDEF]
    crc_inputs = [b"", b"123456789"]
    packing_inputs = [b"", b"\xff", bytes(range(1, 17)), bytes(16)]
    payload_inputs = [
        ("empty", b"", DEFAULT_BLOCK_COLS, True),
        ("all_zero", bytes(16), DEFAULT_BLOCK_COLS, True),
        ("all_zero_unscrambled", bytes(16), 3, False),
        ("sample_record", b'Tanec log\x00{"track":7,"title":"Paper roll"}\x01\xfe', 5, True),
        ("odd_grid", b"123456789", 3, True),
    ]
    vectors = {
        "format": "tanec-exp1-unit1",
        "block_encoding": "15 lowercase hexadecimal digits per 60-bit value",
        "combinadic": [
            {"rank_hex": f"{rank:015x}", "black_cells": unrank_block(rank)} for rank in ranks
        ],
        "invalid_combinadic": [
            {
                "reason": "unused_rank",
                "rank_hex": f"{BLOCK_LIMIT:x}",
                "black_cells": _colex_unrank(BLOCK_LIMIT, 64, 32),
            },
            {"reason": "wrong_weight", "black_cells": list(range(31))},
            {"reason": "wrong_weight", "black_cells": list(range(33))},
        ],
        "crc32c": [
            {"data_hex": data.hex(), "crc_hex": f"{crc32c(data):08x}"} for data in crc_inputs
        ],
        "packing": [],
        "payloads": [],
    }
    for data in packing_inputs:
        blocks, padding_bits = pack_bytes(data)
        vectors["packing"].append({
            "data_hex": data.hex(),
            "blocks_hex": _blocks_hex(blocks),
            "padding_bits": padding_bits,
        })
    for name, data, block_cols, scramble in payload_inputs:
        blocks = encode_payload(data, block_cols, scramble=scramble)
        vectors["payloads"].append({
            "name": name,
            "data_hex": data.hex(),
            "block_cols": block_cols,
            "block_rows": len(blocks) // block_cols,
            "scramble": scramble,
            "blocks_hex": _blocks_hex(blocks),
        })
    return vectors


def render_vectors() -> str:
    return json.dumps(build_vectors(), indent=2) + "\n"


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(render_vectors(), encoding="utf-8")
