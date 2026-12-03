"""Experiment 2: 2x2-dot render for the 384-dot / 203-dpi class printer
(Tane's Lily Print; same width and DPI as the T02 class).
Canvas is exactly 384 dots wide; no clipping: quiet 4 + border 2 around
368 dots of cells = 380, centered with 2-dot side margins.
Same payload, codec and interleave as the M02S prints for comparability.
"""
import json, sys
sys.path.insert(0, "../exp1")
from PIL import Image
import tanec_core, tanec_cells, interleave

PAYLOAD = b"TANEC-EXP2 print test 2026-12-03. " + bytes(range(256))
BLOCK_COLS = 23
CELL = 2

ranks = tanec_core.encode_payload(PAYLOAD, BLOCK_COLS)
order = interleave.permutation(len(ranks) // BLOCK_COLS, BLOCK_COLS)
ranks = interleave.permute(ranks, order)
cells = tanec_cells.ranks_to_cells(ranks, BLOCK_COLS)
rows, cols = len(cells), len(cells[0])
quiet, border = 4, 2
w = cols * CELL + 2 * (quiet + border)   # 380
h = rows * CELL + 2 * (quiet + border)   # 60
canvas = Image.new("1", (w, h), 1)
px = canvas.load()
for x in range(w):
    for y in range(border):
        px[x, y] = 0; px[x, h - 1 - y] = 0
for y in range(h):
    for x in range(border):
        px[x, y] = 0; px[w - 1 - x, y] = 0
for r in range(rows):
    for c in range(cols):
        if cells[r][c]:
            for dy in range(CELL):
                for dx in range(CELL):
                    px[quiet + border + c * CELL + dx, quiet + border + r * CELL + dy] = 0
img = Image.new("1", (384, h + 16), 1)
img.paste(canvas, ((384 - w) // 2, 8))
img.save("out/exp2_lily_2x2.png")
meta = {"payload_len": len(PAYLOAD), "block_cols": BLOCK_COLS, "blocks": len(ranks),
        "cell_rows": rows, "cell_cols": cols, "cell_dots": CELL, "canvas": [384, h + 16],
        "printer_class": "384 dots / 203 dpi (Lily Print)", "interleave": "splitmix64"}
json.dump(meta, open("out/exp2_lily_2x2.png.json", "w"), indent=1)
print("saved out/exp2_lily_2x2.png", img.size, meta)
