import json
from functools import reduce
from itertools import combinations, permutations
from math import comb
from operator import xor
from pathlib import Path
from random import Random

import pytest

from ..golden_vectors import render_vectors
from ..tanec_core import (
    BLOCK_LIMIT,
    DecodeError,
    _colex_rank,
    _colex_unrank,
    add_product_checks,
    crc32c,
    decode_payload,
    encode_payload,
    pack_bytes,
    rank_block,
    unrank_block,
    unpack_bytes,
)


def test_combinadic_against_brute_force_colex_order():
    patterns = sorted(combinations(range(16), 8), key=lambda cells: cells[::-1])
    for rank, cells in enumerate(patterns):
        assert _colex_rank(cells) == rank
        assert _colex_unrank(rank, 16, 8) == list(cells)


def test_combinadic_random_weight_32_sets_and_ranks():
    random = Random(20261203)
    for _ in range(300):
        cells = random.sample(range(64), 32)
        rank = sum(comb(cell, i) for i, cell in enumerate(sorted(cells), 1))
        if rank < BLOCK_LIMIT:
            assert rank_block(cells) == rank
            assert unrank_block(rank) == sorted(cells)
        else:
            with pytest.raises(ValueError, match="unused colex rank"):
                rank_block(cells)
        random_rank = random.randrange(BLOCK_LIMIT)
        assert rank_block(unrank_block(random_rank)) == random_rank


def test_combinadic_boundary_cells_and_invalid_input():
    assert unrank_block(0) == list(range(32))
    assert unrank_block(1) == [*range(31), 32]
    assert rank_block(unrank_block(BLOCK_LIMIT - 1)) == BLOCK_LIMIT - 1
    for bad_rank in (-1, BLOCK_LIMIT, comb(64, 32) - 1):
        with pytest.raises(ValueError):
            unrank_block(bad_rank)
    for cells in (range(31), range(33), [*range(31), 30], [*range(31), 64]):
        with pytest.raises(ValueError):
            rank_block(cells)


@pytest.mark.parametrize("length", range(61))
def test_byte_packing_round_trip(length):
    data = Random(length).randbytes(length)
    blocks, padding = pack_bytes(data)
    assert padding == -8 * length % 60
    assert len(blocks) * 60 == length * 8 + padding
    assert unpack_bytes(blocks, padding) == data


def test_byte_packing_boundary_and_padding_validation():
    blocks, padding = pack_bytes(bytes.fromhex("123456789abcdef1"))
    assert blocks == [0x123456789ABCDEF, 0x100000000000000]
    assert padding == 56
    assert pack_bytes(b"\xff") == ([0xFF0000000000000], 52)
    with pytest.raises(ValueError, match="nonzero padding"):
        unpack_bytes([blocks[0], blocks[1] | 1], padding)
    with pytest.raises(ValueError, match="whole number of bytes"):
        unpack_bytes(blocks, padding - 1)
    with pytest.raises(ValueError, match="60-bit"):
        unpack_bytes([BLOCK_LIMIT], 52)


def test_crc32c_check_value():
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(b"") == 0


def assert_zero_syndromes(blocks, block_cols):
    for start in range(0, len(blocks), block_cols):
        assert reduce(xor, blocks[start:start + block_cols]) == 0
    for col in range(block_cols):
        assert reduce(xor, blocks[col::block_cols]) == 0


def test_product_check_placement():
    blocks = add_product_checks([1, 2, 4, 8, 16, 32], 4)
    assert blocks == [1, 2, 4, 7, 8, 16, 32, 56, 9, 18, 36, 63]
    assert_zero_syndromes(blocks, 4)


@pytest.mark.parametrize("scramble", [False, True])
@pytest.mark.parametrize("block_cols", [2, 3, 5, 23])
@pytest.mark.parametrize("length", [0, 1, 7, 8, 15, 43, 157, 158, 511])
def test_payload_round_trip(length, block_cols, scramble):
    data = Random(length).randbytes(length)
    blocks = encode_payload(data, block_cols, scramble=scramble)
    row_bits = (block_cols - 1) * 60
    expected_data_rows = ((length + 8) * 8 + row_bits - 1) // row_bits
    assert len(blocks) == (expected_data_rows + 1) * block_cols
    assert_zero_syndromes(blocks, block_cols)
    assert decode_payload(blocks, block_cols, set(), scramble=scramble) == data


def test_default_width_and_scrambling():
    data = bytes(157)
    blocks = encode_payload(data)
    assert len(blocks) == 2 * 23
    assert blocks == encode_payload(data, 23, scramble=True)
    assert blocks != encode_payload(data, 23, scramble=False)
    assert decode_payload(blocks, 23, set()) == data


@pytest.fixture(params=[False, True], ids=["unscrambled", "scrambled"])
def encoded(request):
    data = bytes(range(100))
    cols = 5
    return data, cols, request.param, encode_payload(data, cols, scramble=request.param)


def test_single_error_at_every_grid_position(encoded):
    data, cols, scramble, blocks = encoded
    for error in range(len(blocks)):
        received = blocks.copy()
        received[error] ^= (1 << ((error * 7) % 60)) | 1
        assert decode_payload(received, cols, set(), scramble=scramble) == data, error


@pytest.mark.parametrize("count", [1, 2, 3])
def test_every_combination_of_up_to_three_erasures(encoded, count):
    data, cols, scramble, blocks = encoded
    for positions in combinations(range(len(blocks)), count):
        received = blocks.copy()
        for pos in positions:
            received[pos] = None
        assert decode_payload(received, cols, set(positions), scramble=scramble) == data, positions


def test_mixed_error_and_erasure_at_every_ordered_pair(encoded):
    data, cols, scramble, blocks = encoded
    # Includes both the same-row case requiring column restoration and its transpose.
    for error, erasure in permutations(range(len(blocks)), 2):
        received = blocks.copy()
        received[error] ^= 0x100000000000001
        received[erasure] = None
        assert decode_payload(received, cols, {erasure}, scramble=scramble) == data, (error, erasure)


def test_three_errors_that_pass_syndromes_after_miscorrection_fail_crc(encoded):
    _, cols, scramble, blocks = encoded
    received = blocks.copy()
    rectangle = [cols, cols + 1, 2 * cols, 2 * cols + 1]
    error = 0x100000000000001
    for pos in rectangle[:3]:
        received[pos] ^= error
    miscorrected = received.copy()
    miscorrected[rectangle[3]] ^= error
    assert_zero_syndromes(miscorrected, cols)
    with pytest.raises(DecodeError) as failure:
        decode_payload(received, cols, set(), scramble=scramble)
    assert failure.value.reason == "crc_mismatch"


@pytest.mark.parametrize("pattern", [
    [(0, 0), (0, 1), (1, 0), (1, 1)],
    [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)],
], ids=["four_erasure_rectangle", "six_erasure_cycle"])
def test_erasure_stopping_patterns(encoded, pattern):
    _, cols, scramble, blocks = encoded
    erasures = {row * cols + col for row, col in pattern}
    received = blocks.copy()
    for pos in erasures:
        received[pos] = BLOCK_LIMIT
    with pytest.raises(DecodeError) as failure:
        decode_payload(received, cols, erasures, scramble=scramble)
    assert failure.value.reason == "erasures_remain"


def test_uncorrectable_syndromes(encoded):
    _, cols, scramble, blocks = encoded
    received = blocks.copy()
    received[0] ^= 1
    received[cols + 1] ^= 2
    with pytest.raises(DecodeError) as failure:
        decode_payload(received, cols, set(), scramble=scramble)
    assert failure.value.reason == "syndrome_mismatch"


def test_invalid_length_and_nonzero_padding():
    invalid_length, _ = pack_bytes(b"\xff\xff\xff\xff\x00\x00\x00\x00")
    frame = bytes(4)
    invalid_padding, _ = pack_bytes(frame + crc32c(frame).to_bytes(4, "big") + b"\x80")
    for data_blocks in (invalid_length, invalid_padding):
        blocks = add_product_checks(data_blocks, 3)
        with pytest.raises(DecodeError) as failure:
            decode_payload(blocks, 3, set(), scramble=False)
        assert failure.value.reason == "invalid_structure"


def test_golden_vectors_are_current_and_decode():
    fixture = Path(__file__).resolve().parents[1] / "golden_vectors.json"
    text = fixture.read_text(encoding="utf-8")
    assert text == render_vectors()
    vectors = json.loads(text)
    for vector in vectors["combinadic"]:
        assert rank_block(vector["black_cells"]) == int(vector["rank_hex"], 16)
    for vector in vectors["invalid_combinadic"]:
        with pytest.raises(ValueError):
            rank_block(vector["black_cells"])
    for vector in vectors["packing"]:
        blocks = [int(value, 16) for value in vector["blocks_hex"]]
        assert unpack_bytes(blocks, vector["padding_bits"]).hex() == vector["data_hex"]
    for vector in vectors["payloads"]:
        blocks = [int(value, 16) for value in vector["blocks_hex"]]
        data = decode_payload(blocks, vector["block_cols"], set(), scramble=vector["scramble"])
        assert data.hex() == vector["data_hex"]
