"""lead_tool.py get name=url ...   |   lead_tool.py find name "regex" [count] [name regex count ...]"""
import html, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).parent / "srctext"
def get(arg):
    n, u = arg.split("=", 1); raw = D / f"{n}.raw"
    r = subprocess.run(["curl", "-sSL", "--http1.1", "-m", "40", "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131 Safari/537.36", "-o", str(raw), "-w", "%{http_code}", "--", u], capture_output=True, text=True)
    if not raw.exists(): return f"{n}: {r.stderr[:80]}"
    b = raw.read_bytes()
    if b[:4] == b"%PDF": subprocess.run(["pdftotext", "-enc", "UTF-8", str(raw), str(D / f"{n}.txt")], timeout=40)
    else: (D / f"{n}.txt").write_text(html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?s)<(script|style).*?</\1>", " ", b.decode("utf-8", "replace")))), encoding="utf-8")
    return f"{n}: {r.stdout} {len(b)} bytes, text {(D / (n + ".txt")).exists()}"
if sys.argv[1] == "get":
    with ThreadPoolExecutor(8) as p: print("\n".join(p.map(get, sys.argv[2:])))
else:
    a = sys.argv[2:]
    for n, rx, c in zip(a[::3], a[1::3], a[2::3]):
        t = re.sub(r"\s+", " ", (D / f"{n}.txt").read_text(encoding="utf-8", errors="replace")); last = -999; k = 0
        print(f"\n== {n} ({len(t)}) / {rx}")
        for m in re.finditer(rx, t, re.I):
            if m.start() < last + 350: continue
            print("  -", t[max(0, m.start() - 200):m.end() + 260]); last = m.start(); k += 1
            if k == int(c): break
