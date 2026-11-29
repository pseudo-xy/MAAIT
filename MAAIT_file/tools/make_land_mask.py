"""Build the sea/land map the simulator uses from the console's background chart.

    python tools/make_land_mask.py [path/to/map.jpg]

The chart is cropped exactly as the console draws it (centred, to the grid's
1.6 aspect ratio) and split into the LARGE map's 120 x 75 cells. A cell is land
when at least LAND_SHARE of it is not sea-blue. The result is written as plain
text to src/reschu/data/land_cells.txt: 75 lines (row 1 = top of the map) of
120 characters (column 1 = left), '#' = land, '.' = sea. You can edit that file
by hand to flip any cell; re-running this script overwrites it.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

COLS, ROWS = 120, 75
LAND_SHARE = 0.25

root = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "src/reschu/web/static/map.jpg"
im = np.asarray(Image.open(src).convert("RGB")).astype(int)
h, w, _ = im.shape
aspect = COLS / ROWS
if w / h > aspect:
    cw = int(round(h * aspect)); x0 = (w - cw) // 2; im = im[:, x0:x0 + cw]
else:
    ch = int(round(w / aspect)); y0 = (h - ch) // 2; im = im[y0:y0 + ch]
sea = (im[..., 2] - im[..., 0]) > 22            # blue water vs grey/white land
share_sea = np.asarray(Image.fromarray((sea * 255).astype(np.uint8))
                       .resize((COLS, ROWS), Image.BOX)).astype(float) / 255
land = (1 - share_sea) >= LAND_SHARE
out = root / "src/reschu/data/land_cells.txt"
out.write_text("\n".join("".join("#" if v else "." for v in row) for row in land) + "\n")
print(f"{out}: {COLS}x{ROWS}, {int(land.sum())} land cells")
