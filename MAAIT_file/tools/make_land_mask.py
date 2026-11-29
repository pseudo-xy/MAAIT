"""Build the sea/land mask the simulator uses from the console's background map.

    python tools/make_land_mask.py [path/to/map.jpg]

The map image is cropped exactly as the console draws it (centred, to the
grid's 1.6 aspect ratio), split into MASK_W x MASK_H cells, and each cell is
marked land when most of its pixels are not sea-blue. Re-run this whenever the
background map changes; it writes src/reschu/data/land_mask.npy.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MASK_W, MASK_H = 200, 125          # same 1.6 aspect as every MAAIT grid
ASPECT = MASK_W / MASK_H

root = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "src/reschu/web/static/map.jpg"
im = np.asarray(Image.open(src).convert("RGB")).astype(int)
h, w, _ = im.shape
# centre crop to the grid aspect (the console's "cover" crop)
if w / h > ASPECT:
    cw = int(round(h * ASPECT)); x0 = (w - cw) // 2; im = im[:, x0:x0 + cw]
else:
    ch = int(round(w / ASPECT)); y0 = (h - ch) // 2; im = im[y0:y0 + ch]
sea = (im[..., 2] - im[..., 0]) > 22            # blue water vs grey/white land
small = Image.fromarray((sea * 255).astype(np.uint8)).resize((MASK_W, MASK_H), Image.BOX)
land = (np.asarray(small) < 128)                 # True = land; row 0 = top of map
out = root / "src/reschu/data/land_mask.npy"
np.save(out, land)
print(f"{out}: {MASK_W}x{MASK_H}, land {land.mean():.0%}")
