"""Experiment 2 step 1: render a Tanec logical grid for real printing.

Uses the exp1 codec (product checks + scramble) and the SplitMix64 block
interleave, renders cells at a fixed dot size with a quiet zone and a
solid border frame (photo corner finding), on a 576-dot canvas (M02S).
Physical header/sync rows are NOT included yet; this step tests cell
size, dot gain and photo readability of the raw logical grid.
"""
import json, sys
sys.path.insert(0, "../exp1")
from PIL import Image
import tanec_core, tanec_cells, interleave

PAYLOAD = b"TANEC-EXP2 print test 2026-12-03. " + bytes(range(256))
BLOCK_COLS = 23

def render(cell_dots: int, path: str):
    ranks = tanec_core.encode_payload(PAYLOAD, BLOCK_COLS)
    order = interleave.permutation(len(ranks) // BLOCK_COLS, BLOCK_COLS)
    ranks = interleave.permute(ranks, order)
    cells = tanec_cells.ranks_to_cells(ranks, BLOCK_COLS)
    rows, cols = len(cells), len(cells[0])
    quiet, border = 12, 3
    w = cols * cell_dots + 2 * (quiet + border)
    h = rows * cell_dots + 2 * (quiet + border)
    img = Image.new("1", (576, h + 24), 1)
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
                for dy in range(cell_dots):
                    for dx in range(cell_dots):
                        px[quiet + border + c * cell_dots + dx, quiet + border + r * cell_dots + dy] = 0
    img.paste(canvas, ((576 - w) // 2, 12))
    img.save(path)
    meta = {"payload_len": len(PAYLOAD), "block_cols": BLOCK_COLS, "blocks": len(ranks),
            "cell_rows": rows, "cell_cols": cols, "cell_dots": cell_dots,
            "image": path, "interleave": "splitmix64", "product_checks": True}
    json.dump(meta, open(path + ".json", "w"), indent=1)
    print(path, img.size, meta)

render(3, "out/exp2_m02s_3x3.png")
render(2, "out/exp2_m02s_2x2.png")
# self-check: printed (interleaved) ranks -> de-permute -> decode == payload
ranks = tanec_core.encode_payload(PAYLOAD, BLOCK_COLS)
order = interleave.permutation(len(ranks) // BLOCK_COLS, BLOCK_COLS)
printed = interleave.permute(ranks, order)
restored = interleave.permute(printed, interleave.inverse_permutation(order))
back = tanec_core.decode_payload(restored, BLOCK_COLS, set())
assert back == PAYLOAD, "round trip mismatch"
print("round-trip OK, payload", len(PAYLOAD), "bytes,", len(ranks), "blocks")
