"""Tanec v0.5 prototype renderer: data grid + mandatory sync bands.
Variants: sync every K data block rows, K in {4, 8, 16}; 32 data block
rows; same 5000-byte payload for all. Outputs M02S (576w, 3 dots/cell)
and Lily-class (384w, 2 dots/cell) PNGs with all structure inside the
printer width, plus ground-truth cell grids. A digital self-check then
re-reads the rendered grid (band detection via P correlation, number
readback, data decode) to validate format consistency.
"""
import json
from pathlib import Path
import sys

from PIL import Image

if __package__:
    from ..exp1 import interleave, tanec_cells, tanec_core
    from . import syncband
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp1"))
    import interleave
    import syncband
    import tanec_cells
    import tanec_core

PAYLOAD = (b"TANEC-EXP2 v0.5 sync test 2026-12-03. " * 140)[:5000]
BLOCK_COLS = 23


def build_grid(K):
    ranks = tanec_core.encode_payload(PAYLOAD, BLOCK_COLS)
    n_data_rows = len(ranks) // BLOCK_COLS
    order = interleave.permutation(n_data_rows, BLOCK_COLS)
    ranks_p = interleave.permute(ranks, order)
    data_cells = tanec_cells.ranks_to_cells(ranks_p, BLOCK_COLS)
    slots = [("start", syncband.start_band())]
    sync_idx = 0
    for r in range(n_data_rows):
        slots.append(("data", data_cells[r * 8:(r + 1) * 8]))
        if (r + 1) % K == 0 and (r + 1) < n_data_rows:
            slots.append((f"sync{sync_idx}", syncband.sync_band(sync_idx)))
            sync_idx += 1
    slots.append(("end", syncband.end_band()))
    grid = [row for _, band in slots for row in band]
    return slots, grid

def render(grid, cell_dots, width, quiet, border, path):
    rows, cols = len(grid), len(grid[0])
    cw = cols * cell_dots + 2 * (quiet + border)
    ch = rows * cell_dots + 2 * (quiet + border)
    assert cw <= width, f"content {cw} exceeds printer width {width}"
    img = Image.new("1", (width, ch + 16), 1)
    ox, oy = (width - cw) // 2, 8
    px = img.load()
    for x in range(cw):
        for y in range(border):
            px[ox + x, oy + y] = 0; px[ox + x, oy + ch - 1 - y] = 0
    for y in range(ch):
        for x in range(border):
            px[ox + x, oy + y] = 0; px[ox + cw - 1 - x, oy + y] = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c]:
                for dy in range(cell_dots):
                    for dx in range(cell_dots):
                        px[ox + quiet + border + c * cell_dots + dx,
                           oy + quiet + border + r * cell_dots + dy] = 0
    img.save(path)
    return img.size

def self_check(slots, grid):
    # detect bands from the grid itself: slot band rows 0-1 correlate with P
    P = syncband.P
    def corr(rows):
        vals = []
        for r in rows:
            agree = sum(1 for a, b in zip(r, P) if a == b)
            vals.append(agree / len(P))
        return max(vals)
    kinds = []
    data_rows = []
    nums = []
    pos = 0
    for name, band in slots:
        g = grid[pos:pos + 8]; pos += 8
        c = corr([g[0], g[1], g[6], g[7]])
        if name == "data":
            assert c < 0.85, f"data band looks like sync (corr {c:.2f})"
            kinds.append("data"); data_rows.extend(g)
        elif name == "start":
            assert g[0] == [1] * 184 and c > 0.99; kinds.append("start")
        elif name == "end":
            assert g[7] == [1] * 184 and c > 0.99; kinds.append("end")
        else:
            n = syncband.read_number_field(g[2:6])
            assert n is not None and c > 0.99
            kinds.append(f"sync{n}"); nums.append(n)
    assert nums == list(range(len(nums))), nums
    assert len(data_rows) % 8 == 0
    n_data_rows = len(data_rows) // 8
    got_ranks = []
    for br in range(n_data_rows):
        for bc in range(BLOCK_COLS):
            block = [row[bc * 8:(bc + 1) * 8] for row in data_rows[br * 8:(br + 1) * 8]]
            got_ranks.append(tanec_cells.pattern_to_rank(block))
    order = interleave.permutation(n_data_rows, BLOCK_COLS)
    inv = interleave.inverse_permutation(order)
    back = tanec_core.decode_payload(interleave.permute(got_ranks, inv), BLOCK_COLS, set())
    assert back == PAYLOAD
    return kinds


def main():
    results = {}
    for K in (4, 8, 16):
        slots, grid = build_grid(K)
        kinds = self_check(slots, grid)
        m = render(grid, 3, 576, 4, 3, f"out/v05_k{K}_m02s.png")
        l = render(grid, 2, 384, 4, 2, f"out/v05_k{K}_lily.png")
        with open(f"out/v05_k{K}_grid.json", "w") as f:
            json.dump({"K": K, "slots": kinds, "cell_rows": len(grid), "payload_len": len(PAYLOAD)}, f)
        results[K] = {"slots": len(slots), "cell_rows": len(grid), "m02s": m, "lily": l}
        print(f"K={K}: slots={len(slots)} cell_rows={len(grid)} m02s={m} lily={l} self-check OK")
    print("payload rows:", kinds.count("data"), "all variants OK")


if __name__ == "__main__":
    main()
