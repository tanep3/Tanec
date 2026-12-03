"""Render the Promenade MIDI as a K=8 M02S sheet and verify its digital round trip."""

import json
from pathlib import Path
import sys

if __package__:
    from ..exp1 import interleave, tanec_cells, tanec_core
    from . import container, syncband
    from .render_v05 import BLOCK_COLS, render
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp1"))
    import container
    import interleave
    import syncband
    import tanec_cells
    import tanec_core
    from render_v05 import BLOCK_COLS, render


K = 8
MIDI_PATH = Path("/tmp/promenade.mid")
OUT_DIR = Path(__file__).resolve().parent / "out"
TITLE = "Promenade - Pictures at an Exhibition"
SIDE = tanec_cells.BLOCK_SIDE


def build_grid(ranks: list[int]) -> tuple[list[str], list[list[int]]]:
    """Insert START, END, and numbered sync bands into the encoded grid."""
    data_block_rows = len(ranks) // BLOCK_COLS
    order = interleave.permutation(data_block_rows, BLOCK_COLS)
    cells = tanec_cells.ranks_to_cells(interleave.permute(ranks, order), BLOCK_COLS)
    slots = ["start"]
    grid = syncband.start_band()
    for row in range(data_block_rows):
        if row and row % K == 0:
            index = row // K - 1
            slots.append(f"sync{index}")
            grid.extend(syncband.sync_band(index))
        slots.append("data")
        grid.extend([int(cell) for cell in line] for line in cells[row * SIDE:(row + 1) * SIDE])
    slots.append("end")
    grid.extend(syncband.end_band())
    return slots, grid


def decode_grid(grid: list[list[int]]) -> bytes:
    """Read a digital grid without using the encoder's slots or ranks."""
    total_slots, block_cols = tanec_cells.block_shape(grid)
    if block_cols != BLOCK_COLS or total_slots < 4:
        raise ValueError("invalid sheet dimensions")
    if grid[:SIDE] != syncband.start_band() or grid[-SIDE:] != syncband.end_band():
        raise ValueError("invalid START or END band")
    data_cells = []
    for slot in range(1, total_slots - 1):
        band = grid[slot * SIDE:(slot + 1) * SIDE]
        if slot % (K + 1) == 0:
            index = slot // (K + 1) - 1
            if slot == total_slots - 2 or band != syncband.sync_band(index):
                raise ValueError(f"invalid sync band at slot {slot}")
        else:
            data_cells.extend(band)
    physical_ranks, erasures = tanec_cells.read_blocks(data_cells, max_deviation=0)
    if erasures:
        raise ValueError("invalid block pattern in digital grid")
    order = interleave.permutation(len(data_cells) // SIDE, BLOCK_COLS)
    logical_ranks = interleave.permute(physical_ranks, interleave.inverse_permutation(order))
    return tanec_core.decode_payload(logical_ranks, BLOCK_COLS, set())


def main() -> None:
    midi = MIDI_PATH.read_bytes()
    payload = container.build_container(
        midi, filename=MIDI_PATH.name, mime_type="audio/midi", title=TITLE
    )
    ranks = tanec_core.encode_payload(payload, BLOCK_COLS)
    slots, grid = build_grid(ranks)
    segments, _ = container.parse_container(decode_grid(grid))
    file_segment, = (segment for segment in segments if segment.type_id == container.GENERIC_FILE)
    _, _, recovered = container.parse_file_segment(file_segment.body)
    if recovered != midi:
        raise AssertionError("recovered MIDI does not match the original bytes")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "promenade_k8_m02s.png"
    size = render(grid, cell_dots=3, width=576, quiet=4, border=3, path=png_path)
    data_block_rows = len(ranks) // BLOCK_COLS
    truth = {
        "K": K,
        "slots": slots,
        "data_block_rows": data_block_rows,
        "cell_rows": len(grid),
        "payload_len": len(payload),
        "cells": grid,
    }
    (OUT_DIR / "promenade_k8_grid.json").write_text(
        json.dumps(truth, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print(f"Container byte length: {len(payload)}")
    print(f"Data block rows (including column checks): {data_block_rows}")
    print(f"Total slots: {len(slots)}")
    print(f"Sheet pixel size: {size[0]} x {size[1]}")
    print("ROUNDTRIP OK")


if __name__ == "__main__":
    main()
