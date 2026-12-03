"""Convert Unit 1 block ranks to and from row-major grids of Boolean cells."""

from collections.abc import Sequence

if __package__:
    from .tanec_core import BLACK_COUNT, rank_block, unrank_block
else:
    from tanec_core import BLACK_COUNT, rank_block, unrank_block

BLOCK_SIDE = 8
CellGrid = list[list[bool]]


def block_shape(cells: CellGrid) -> tuple[int, int]:
    """Return (block rows, block columns) for a nonempty whole-block grid."""
    height = len(cells)
    width = len(cells[0]) if cells else 0
    if not width or height % BLOCK_SIDE or width % BLOCK_SIDE:
        raise ValueError("expected nonempty cell grid with dimensions divisible by 8")
    if any(len(row) != width for row in cells):
        raise ValueError("expected rectangular cell grid")
    return height // BLOCK_SIDE, width // BLOCK_SIDE


def ranks_to_cells(ranks: Sequence[int], block_cols: int) -> CellGrid:
    """Render flattened row-major ranks as a grid with True for black cells."""
    if type(block_cols) is not int or block_cols < 1 or not ranks or len(ranks) % block_cols:
        raise ValueError("ranks must fill one or more complete block rows")
    cells = [[False] * (block_cols * BLOCK_SIDE) for _ in range(len(ranks) // block_cols * BLOCK_SIDE)]
    for pos, rank in enumerate(ranks):
        block_row, block_col = divmod(pos, block_cols)
        for index in unrank_block(rank):
            row, col = divmod(index, BLOCK_SIDE)
            cells[block_row * BLOCK_SIDE + row][block_col * BLOCK_SIDE + col] = True
    return cells


def rank_to_pattern(rank: int) -> CellGrid:
    """Render one rank as an 8×8 pattern."""
    return ranks_to_cells([rank], 1)


def _black_indices(cells: CellGrid, top: int, left: int) -> list[int]:
    return [
        row * BLOCK_SIDE + col
        for row in range(BLOCK_SIDE)
        for col, black in enumerate(cells[top + row][left:left + BLOCK_SIDE])
        if black
    ]


def pattern_to_rank(pattern: CellGrid) -> int:
    """Rank an exact 8×8 pattern, raising ValueError for an invalid codeword."""
    if block_shape(pattern) != (1, 1):
        raise ValueError("expected a single 8×8 pattern")
    return rank_block(_black_indices(pattern, 0, 0))


def read_blocks(cells: CellGrid, max_deviation: int = 2) -> tuple[list[int | None], set[int]]:
    """Return the received ranks and row-major indices erased by the reader.

    Erase a block when abs(observed black count - 32) exceeds max_deviation.
    Otherwise take the first 32 cells in order of black before white, breaking
    ties by ascending row-major cell index. An unused colex rank is also an
    erasure and is returned as None. The threshold is 0..31 so a blank
    block, including a dropout, always erases.
    """
    if type(max_deviation) is not int or not 0 <= max_deviation < BLACK_COUNT:
        raise ValueError("max_deviation must be an integer in 0..31")
    block_rows, block_cols = block_shape(cells)
    ranks = []
    erasures = set()
    for row in range(block_rows):
        for col in range(block_cols):
            black = _black_indices(cells, row * BLOCK_SIDE, col * BLOCK_SIDE)
            if abs(len(black) - BLACK_COUNT) <= max_deviation:
                if len(black) < BLACK_COUNT:
                    observed_black = set(black)
                    white = (i for i in range(BLOCK_SIDE ** 2) if i not in observed_black)
                    black.extend(next(white) for _ in range(BLACK_COUNT - len(black)))
                try:
                    ranks.append(rank_block(black[:BLACK_COUNT]))
                except ValueError:
                    pass  # The snapped pattern has an unused colex rank.
                else:
                    continue
            erasures.add(len(ranks))
            ranks.append(None)
    return ranks, erasures
