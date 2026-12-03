"""Deterministic SplitMix64 block interleave for Experiment 1."""

from collections.abc import Sequence
from typing import TypeVar

_MASK = (1 << 64) - 1
T = TypeVar("T")


def permutation(block_rows: int, block_cols: int) -> list[int]:
    """Return source indices in physical order via descending Fisher–Yates.

    The initial SplitMix64 state packs the unsigned row count in the high
    32 bits and the column count in the low 32 bits. To draw from a range
    of size n, discard 64-bit draws below 2**64 % n before taking modulo n.
    """
    if any(type(size) is not int or not 0 < size < 1 << 32 for size in (block_rows, block_cols)):
        raise ValueError("block dimensions must be positive unsigned 32-bit integers")
    state = (block_rows << 32) | block_cols
    order = list(range(block_rows * block_cols))
    for index in range(len(order) - 1, 0, -1):
        size = index + 1
        cutoff = (1 << 64) % size
        while True:
            state = (state + 0x9E3779B97F4A7C15) & _MASK
            value = state
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
            value ^= value >> 31
            if value >= cutoff:
                break
        swap = value % size
        order[index], order[swap] = order[swap], order[index]
    return order


def inverse_permutation(order: Sequence[int]) -> list[int]:
    """Return the permutation that restores logical order."""
    inverse = [0] * len(order)
    for dest, source in enumerate(order):
        inverse[source] = dest
    return inverse


def permute(values: Sequence[T], order: Sequence[int]) -> list[T]:
    """Select one source index per destination in order."""
    if len(values) != len(order):
        raise ValueError("permutation and values must have the same length")
    return [values[source] for source in order]
