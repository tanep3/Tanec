"""Logical codec for Tanec Experiment 1, Unit 1.

The experiment frame is a 4-byte unsigned big-endian payload length, the
payload, and a 4-byte big-endian CRC-32C of the length and payload. The
length stands in for the payload length in the future bootstrap header.
Zero bits fill the last 60-bit block and the remaining data slots in its
row. The optional PRBS covers the entire padded data bitstream. Product
checks follow, and the grid uses row-major order with the identity interleave.
"""

from collections.abc import Iterable, Sequence
from functools import reduce
from math import comb
from operator import xor
from typing import TypeGuard

BLOCK_BITS = 60
BLOCK_LIMIT = 1 << BLOCK_BITS
DEFAULT_BLOCK_COLS = 23
CELL_COUNT = 64
BLACK_COUNT = 32
_LENGTH_BYTES = 4
_CRC_BYTES = 4
_WORD_MASK = 0xFFFFFFFF


def _colex_rank(black_cells: Sequence[int]) -> int:
    return sum(comb(cell, i) for i, cell in enumerate(black_cells, start=1))


def _colex_unrank(rank: int, cell_count: int, weight: int) -> list[int]:
    cells = [0] * weight
    cell = cell_count - 1
    for i in range(weight, 0, -1):
        while comb(cell, i) > rank:
            cell -= 1
        cells[i - 1] = cell
        rank -= comb(cell, i)
        cell -= 1
    return cells


def _is_block(value: object) -> TypeGuard[int]:
    return type(value) is int and 0 <= value < BLOCK_LIMIT


def rank_block(black_cells: Iterable[int]) -> int:
    """Rank the 32 black (1) cells, numbered 0–63 from the top left row-major.

    Raise ValueError for invalid cell sets and unused colex ranks.
    """
    cells = list(black_cells)
    if (
        len(cells) != BLACK_COUNT
        or any(type(cell) is not int or not 0 <= cell < CELL_COUNT for cell in cells)
        or len(set(cells)) != BLACK_COUNT
    ):
        raise ValueError("expected 32 distinct black cell indices in 0..63")
    rank = _colex_rank(sorted(cells))
    if rank >= BLOCK_LIMIT:
        raise ValueError("black cell pattern has an unused colex rank")
    return rank


def unrank_block(rank: int) -> list[int]:
    """Return the sorted black cell indices for a valid 60-bit rank."""
    if not _is_block(rank):
        raise ValueError("rank must be a 60-bit unsigned integer")
    return _colex_unrank(rank, CELL_COUNT, BLACK_COUNT)


def pack_bytes(data: bytes) -> tuple[list[int], int]:
    """Pack bytes MSB first, the experiment convention, and return blocks and pad bits.

    The final block is right-padded with zero bits when needed.
    """
    blocks = []
    pending = 0
    pending_bits = 0
    for byte in data:
        pending = (pending << 8) | byte
        pending_bits += 8
        if pending_bits >= BLOCK_BITS:
            pending_bits -= BLOCK_BITS
            blocks.append(pending >> pending_bits)
            pending &= (1 << pending_bits) - 1
    padding_bits = 0
    if pending_bits:
        padding_bits = BLOCK_BITS - pending_bits
        blocks.append(pending << padding_bits)
    return blocks, padding_bits


def unpack_bytes(blocks: Sequence[int], padding_bits: int) -> bytes:
    """Unpack MSB-first blocks using the explicit count of trailing zero bits."""
    if type(padding_bits) is not int or not 0 <= padding_bits < BLOCK_BITS:
        raise ValueError("padding_bits must be an integer in 0..59")
    bit_count = len(blocks) * BLOCK_BITS - padding_bits
    if bit_count < 0 or bit_count % 8:
        raise ValueError("padding must leave a whole number of bytes")
    byte_count = bit_count // 8
    output = bytearray()
    pending = 0
    pending_bits = 0
    for block in blocks:
        if not _is_block(block):
            raise ValueError("block must be a 60-bit unsigned integer")
        pending = (pending << BLOCK_BITS) | block
        pending_bits += BLOCK_BITS
        while pending_bits >= 8 and len(output) < byte_count:
            pending_bits -= 8
            output.append(pending >> pending_bits)
            pending &= (1 << pending_bits) - 1
    if pending:
        raise ValueError("nonzero padding bits")
    return bytes(output)


def _crc32c_table() -> tuple[int, ...]:
    # Reflected representation of the Castagnoli polynomial 0x1EDC6F41.
    polynomial = 0x82F63B78
    table = []
    for byte in range(256):
        remainder = byte
        for _ in range(8):
            remainder = (remainder >> 1) ^ (polynomial if remainder & 1 else 0)
        table.append(remainder)
    return tuple(table)


_CRC32C_TABLE = _crc32c_table()


def crc32c(data: bytes) -> int:
    """Calculate reflected CRC-32C with init and xorout both 0xFFFFFFFF."""
    crc = _WORD_MASK
    for byte in data:
        crc = (crc >> 8) ^ _CRC32C_TABLE[(crc ^ byte) & 0xFF]
    return crc ^ _WORD_MASK


def _scramble_blocks(blocks: Sequence[int]) -> list[int]:
    """XOR the padded stream with a fixed xorshift32 PRBS, restarting per frame.

    Seed 0x6D2B79F5. Each iteration applies shifts left 13, right 17, left
    5 to an unsigned 32-bit state and emits the updated state MSB first.
    The emitted bits run across block and row boundaries without resets.
    Applying the same XOR again restores the input.
    """
    state = 0x6D2B79F5
    pending = 0
    pending_bits = 0
    output = []
    for block in blocks:
        while pending_bits < BLOCK_BITS:
            state ^= (state << 13) & _WORD_MASK
            state ^= state >> 17
            state ^= (state << 5) & _WORD_MASK
            pending = (pending << 32) | state
            pending_bits += 32
        pending_bits -= BLOCK_BITS
        output.append(block ^ (pending >> pending_bits))
        pending &= (1 << pending_bits) - 1
    return output


def _data_cols(block_cols: int) -> int:
    if type(block_cols) is not int or block_cols < 2:
        raise ValueError("block_cols must include at least one data column and one check column")
    return block_cols - 1


def add_product_checks(
    data_blocks: Sequence[int], block_cols: int = DEFAULT_BLOCK_COLS
) -> list[int]:
    """Add checks to complete rows of data, returning the flattened grid.

    block_cols is the total width including the rightmost check column.
    The final row contains the column checks and the bottom-right corner.
    """
    data_cols = _data_cols(block_cols)
    if not data_blocks or len(data_blocks) % data_cols:
        raise ValueError("data blocks must fill one or more complete data rows")
    if any(not _is_block(block) for block in data_blocks):
        raise ValueError("block must be a 60-bit unsigned integer")
    grid = []
    column_checks = [0] * block_cols
    for start in range(0, len(data_blocks), data_cols):
        row = list(data_blocks[start:start + data_cols])
        row.append(reduce(xor, row, 0))
        for col, block in enumerate(row):
            column_checks[col] ^= block
        grid.extend(row)
    return grid + column_checks


def _encode_data_blocks(data: bytes, data_cols: int, scramble: bool) -> list[int]:
    frame = len(data).to_bytes(_LENGTH_BYTES, "big") + data
    frame += crc32c(frame).to_bytes(_CRC_BYTES, "big")
    blocks, _ = pack_bytes(frame)
    blocks.extend([0] * (-len(blocks) % data_cols))
    # XOR on the packed blocks is equivalent to scrambling the padded bitstream.
    return _scramble_blocks(blocks) if scramble else blocks


def encode_payload(
    data: bytes, block_cols: int = DEFAULT_BLOCK_COLS, *, scramble: bool = True
) -> list[int]:
    """Frame and encode a payload into a row-major grid of 60-bit values."""
    blocks = _encode_data_blocks(data, _data_cols(block_cols), scramble)
    return add_product_checks(blocks, block_cols)


class DecodeError(ValueError):
    """Decoding failed. The reason attribute is a machine-readable string."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _line_xor(grid: Sequence[int], line: range) -> int:
    return reduce(xor, (grid[pos] for pos in line), 0)


def _peel(grid: list[int], missing: set[int], lines: Sequence[range]) -> None:
    while missing:
        previous_count = len(missing)
        for line in lines:
            unknown = missing.intersection(line)
            if len(unknown) == 1:
                pos = unknown.pop()
                grid[pos] = _line_xor(grid, line)
                missing.remove(pos)
        if len(missing) == previous_count:
            raise DecodeError("erasures_remain", "erasures remain after peeling")


def _correct_single_error(
    grid: list[int], rows: Sequence[range], cols: Sequence[range]
) -> bool:
    row_errors = [(row, value) for row in rows if (value := _line_xor(grid, row))]
    col_errors = [(col, value) for col in cols if (value := _line_xor(grid, col))]
    if not row_errors and not col_errors:
        return True
    if len(row_errors) != 1 or len(col_errors) != 1:
        return False
    row, row_error = row_errors[0]
    col, col_error = col_errors[0]
    if row_error != col_error:
        return False
    grid[row.start + col.start] ^= row_error
    return all(_line_xor(grid, line) == 0 for line in (*rows, *cols))


def _read_data_frame(
    blocks: Sequence[int], data_cols: int, scramble: bool, *, check_padding: bool = True
) -> bytes:
    if scramble:
        blocks = _scramble_blocks(blocks)
    partial_byte_bits = len(blocks) * BLOCK_BITS % 8
    if partial_byte_bits and not check_padding:
        # The CRC-only control ignores bits outside the frame.
        blocks = [*blocks[:-1], blocks[-1] & ~((1 << partial_byte_bits) - 1)]
    try:
        padded = unpack_bytes(blocks, partial_byte_bits)
    except ValueError as exc:
        raise DecodeError("invalid_structure", "nonzero partial-byte padding") from exc

    payload_size = int.from_bytes(padded[:_LENGTH_BYTES], "big")
    payload_end = _LENGTH_BYTES + payload_size
    frame_end = payload_end + _CRC_BYTES
    row_bits = data_cols * BLOCK_BITS
    expected_rows = (frame_end * 8 + row_bits - 1) // row_bits
    if frame_end > len(padded) or (check_padding and expected_rows != len(blocks) // data_cols):
        raise DecodeError("invalid_structure", "payload length does not match the grid")
    expected_crc = int.from_bytes(padded[payload_end:frame_end], "big")
    if crc32c(padded[:payload_end]) != expected_crc:
        raise DecodeError("crc_mismatch", "CRC-32C mismatch")
    if check_padding and any(padded[frame_end:]):
        raise DecodeError("invalid_structure", "nonzero frame padding")
    return padded[_LENGTH_BYTES:payload_end]


def _read_frame(grid: Sequence[int], block_cols: int, scramble: bool) -> bytes:
    blocks = [
        grid[pos] for pos in range(len(grid) - block_cols) if pos % block_cols != block_cols - 1
    ]
    return _read_data_frame(blocks, block_cols - 1, scramble)


def decode_payload(
    blocks: Sequence[int | None], block_cols: int, erasures: set[int], *, scramble: bool = True
) -> bytes:
    """Recover a payload or raise DecodeError with an explicit failure reason.

    Erasures are row-major indices. Values at those positions are ignored.
    Use the same scramble setting as the encoder.
    """
    if (
        type(block_cols) is not int
        or block_cols < 2
        or len(blocks) < 2 * block_cols
        or len(blocks) % block_cols
    ):
        raise DecodeError("invalid_structure", "invalid product-check grid dimensions")
    missing = set(erasures)
    if any(type(pos) is not int or not 0 <= pos < len(blocks) for pos in missing):
        raise DecodeError("invalid_structure", "erasure index is outside the grid")
    grid = []
    for pos, block in enumerate(blocks):
        if pos in missing:
            grid.append(0)
        elif _is_block(block):
            grid.append(block)
        else:
            raise DecodeError("invalid_structure", "received block is outside the 60-bit range")
    rows = [range(start, start + block_cols) for start in range(0, len(grid), block_cols)]
    cols = [range(col, len(grid), block_cols) for col in range(block_cols)]

    if len(missing) == 1:
        pos = next(iter(missing))
        row, col = divmod(pos, block_cols)
        candidates = []
        for line in (rows[row], cols[col]):
            candidate = grid.copy()
            candidate[pos] = _line_xor(candidate, line)
            candidates.append(candidate)
    else:
        _peel(grid, missing, (*rows, *cols))
        candidates = [grid]

    passing = {}
    frame_error = None
    for candidate in candidates:
        if not _correct_single_error(candidate, rows, cols):
            continue
        try:
            payload = _read_frame(candidate, block_cols, scramble)
        except DecodeError as exc:
            if frame_error is None or exc.reason == "crc_mismatch":
                frame_error = exc
        else:
            passing[tuple(candidate)] = payload

    if len(passing) > 1:
        raise DecodeError("ambiguous", "distinct recovery candidates passed verification")
    if passing:
        return next(iter(passing.values()))
    if frame_error is not None:
        raise frame_error
    raise DecodeError("syndrome_mismatch", "row and column XOR syndromes disagree")
