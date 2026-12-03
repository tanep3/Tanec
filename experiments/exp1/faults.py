"""Seeded cell faults, each returning a copy and a set of hit block indices.

Indices are physical row-major positions. A hit means a cell was flipped or
selected for swapping or forcing, even if forcing left its value unchanged.
Geometric faults choose their positions uniformly from placements that fit.
"""

from collections.abc import Iterable
from random import Random

if __package__:
    from .tanec_cells import BLOCK_SIDE, CellGrid, block_shape
else:
    from tanec_cells import BLOCK_SIDE, CellGrid, block_shape

FaultResult = tuple[CellGrid, set[int]]


def _block_index(row: int, col: int, block_cols: int) -> int:
    return (row // BLOCK_SIDE) * block_cols + col // BLOCK_SIDE


def _check_probability(probability: float) -> None:
    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1]")


def random_flips(cells: CellGrid, rng: Random, *, p: float) -> FaultResult:
    """Flip each cell independently with probability p."""
    _, block_cols = block_shape(cells)
    _check_probability(p)
    output = [row.copy() for row in cells]
    hit = set()
    for row, values in enumerate(output):
        for col, value in enumerate(values):
            if rng.random() < p:
                values[col] = not value
                hit.add(_block_index(row, col, block_cols))
    return output, hit


def same_count_swaps(
    cells: CellGrid, rng: Random, *, blocks: int, pairs_per_block: int = 1
) -> FaultResult:
    """Swap distinct black–white pairs within each of the selected blocks."""
    block_rows, block_cols = block_shape(cells)
    if pairs_per_block < 1:
        raise ValueError("pairs_per_block must be positive")
    output = [row.copy() for row in cells]
    hit = set(rng.sample(range(block_rows * block_cols), blocks))
    for pos in sorted(hit):
        block_row, block_col = divmod(pos, block_cols)
        by_color = ([], [])
        for row in range(block_row * BLOCK_SIDE, (block_row + 1) * BLOCK_SIDE):
            for col in range(block_col * BLOCK_SIDE, (block_col + 1) * BLOCK_SIDE):
                by_color[cells[row][col]].append((row, col))
        for color, positions in enumerate(by_color):
            for row, col in rng.sample(positions, pairs_per_block):
                output[row][col] = not bool(color)
    return output, hit


def _rectangle(top: int, left: int, height: int, width: int) -> Iterable[tuple[int, int]]:
    return (
        (row, col)
        for row in range(top, top + height)
        for col in range(left, left + width)
    )


def _origin(rng: Random, rows: int, cols: int, height: int, width: int) -> tuple[int, int]:
    if not 1 <= height <= rows or not 1 <= width <= cols:
        raise ValueError("fault footprint must fit inside the grid")
    return rng.randrange(rows - height + 1), rng.randrange(cols - width + 1)


def _force(
    cells: CellGrid, rng: Random, positions: Iterable[tuple[int, int]], value: bool, q: float
) -> FaultResult:
    _check_probability(q)
    block_cols = len(cells[0]) // BLOCK_SIDE
    output = [row.copy() for row in cells]
    hit = set()
    for row, col in positions:
        if q == 1 or rng.random() < q:
            output[row][col] = value
            hit.add(_block_index(row, col, block_cols))
    return output, hit


def rectangular_stain(
    cells: CellGrid, rng: Random, *, height: int, width: int, q: float, value: bool = True
) -> FaultResult:
    """Force each cell in a randomly placed rectangle with probability q."""
    rows, cols = block_shape(cells)
    top, left = _origin(rng, rows * BLOCK_SIDE, cols * BLOCK_SIDE, height, width)
    return _force(cells, rng, _rectangle(top, left, height, width), value, q)


def circular_stain(
    cells: CellGrid, rng: Random, *, radius: int, q: float, value: bool = True
) -> FaultResult:
    """Force cells in a disk of integer cell radius with probability q."""
    rows, cols = block_shape(cells)
    side = 2 * radius + 1
    top, left = _origin(rng, rows * BLOCK_SIDE, cols * BLOCK_SIDE, side, side)
    positions = (
        (row, col)
        for row, col in _rectangle(top, left, side, side)
        if (row - top - radius) ** 2 + (col - left - radius) ** 2 <= radius ** 2
    )
    return _force(cells, rng, positions, value, q)


def scratch(
    cells: CellGrid, rng: Random, *, orientation: str, width: int, value: bool = False
) -> FaultResult:
    """Force a full-length vertical or horizontal band of the given cell width."""
    rows, cols = block_shape(cells)
    if orientation == "vertical":
        height, breadth = rows * BLOCK_SIDE, width
    elif orientation == "horizontal":
        height, breadth = width, cols * BLOCK_SIDE
    else:
        raise ValueError("orientation must be vertical or horizontal")
    return rectangular_stain(cells, rng, height=height, width=breadth, q=1, value=value)


def block_dropout(cells: CellGrid, rng: Random, *, height: int, width: int) -> FaultResult:
    """Blank a block-aligned rectangle, representing unreadable blocks as white.

    The reader erases these blocks from the observed black count alone.
    Height and width are in blocks.
    """
    rows, cols = block_shape(cells)
    top, left = _origin(rng, rows, cols, height, width)
    positions = _rectangle(top * BLOCK_SIDE, left * BLOCK_SIDE, height * BLOCK_SIDE, width * BLOCK_SIDE)
    return _force(cells, rng, positions, False, 1)
