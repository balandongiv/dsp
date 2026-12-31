"""Join contact sheets three by three for a quick look: python group.py <slide-id> ..."""
import sys
from pathlib import Path
from PIL import Image
S = Path(__file__).resolve().parents[1] / "shots"
ids = sys.argv[1:]
for k in range(0, len(ids), 3):
    ims = [Image.open(S / f"{i}.png") for i in ids[k:k + 3]]
    ims = [i.resize((760, round(i.height * 760 / i.width))) for i in ims]
    o = Image.new("RGB", (760 * len(ims), max(i.height for i in ims)), "white")
    for j, i in enumerate(ims): o.paste(i, (760 * j, 0))
    o.save(S / f"_g{k // 3}.png")
