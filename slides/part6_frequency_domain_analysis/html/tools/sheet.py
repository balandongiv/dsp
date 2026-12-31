"""Picture slides four to a page for the eye: python sheet.py <id> ... -> shots/_picN.png (last step of each)."""
import sys
from pathlib import Path
from PIL import Image
S = Path(__file__).resolve().parents[1] / "shots"
ids = sys.argv[1:]
for k in range(0, len(ids), 4):
    o = Image.new("RGB", (1920, 910 if len(ids[k:]) > 2 else 455), "white")
    for j, i in enumerate(ids[k:k + 4]): o.paste(Image.open(S / f"{i}.png").crop((0, 0, 1380, 654)).resize((960, 455)), (j % 2 * 960, j // 2 * 455))
    o.save(S / f"_pic{k // 4}.png")
