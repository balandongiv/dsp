"""Download the sources of a storyboard and test its quotes word for word.

  sources.py fetch  <part>   evidence.json URLs -> storyboard/_work/sources/<ID>.html or .pdf (only the missing ones)
  sources.py quotes <part>   every quote must stand literally in its downloaded source

A page that does not load, or a scan, must be opened by hand; save its text as _work/sources/<ID>.txt.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from storyboard import load, part_folder  # noqa: E402

BROWSER = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131 Safari/537.36"


def saved(folder: Path, key: str) -> Path | None:
    return next((folder / f"{key}{end}" for end in (".txt", ".pdf", ".html") if (folder / f"{key}{end}").exists()), None)


def fetch(entry: dict, folder: Path) -> str:
    if saved(folder, entry["id"]):
        return f"{entry['id']}: already there"
    raw = folder / f"{entry['id']}.part"
    run = subprocess.run(["curl", "-sSL", "--http1.1", "-m", "50", "-A", BROWSER, "-o", str(raw), "-w", "%{http_code}", "--", entry["url"]],
                         capture_output=True, text=True)
    if run.returncode or run.stdout.strip() != "200":
        raw.unlink(missing_ok=True)
        return f"{entry['id']}: NOT LOADED ({run.stdout.strip() or run.stderr.strip()}) {entry['url']}"
    start = raw.read_bytes()[:3000]
    if b"recaptcha" in start.lower() or b"just a moment" in start.lower():
        raw.unlink()
        return f"{entry['id']}: NOT LOADED (robot check, open it in a browser) {entry['url']}"
    pdf = start[:4] == b"%PDF"
    raw.rename(raw.with_suffix(".pdf" if pdf else ".html"))
    return f"{entry['id']}: saved"


def text_of(path: Path) -> list[str]:
    """The text of a source; a PDF in reading order and in page layout, because columns break sentences."""
    if path.suffix == ".pdf":
        return [subprocess.run(["pdftotext", *mode, "-enc", "UTF-8", str(path), "-"], capture_output=True).stdout.decode("utf-8", "replace")
                for mode in ([], ["-layout"])]
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".html":
        text = re.sub(r"(?s)<(script|style).*?</\1>", " ", text)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return [text]


def plain(text: str) -> str:
    """Letters and digits only, so line breaks, dashes and quotation marks do not matter."""
    text = re.sub(r"-\s*\n\s*", "", text.lower().replace("ﬁ", "fi").replace("ﬂ", "fl"))
    return "".join(c for c in text if c.isalnum())


def quote_result(entry: dict, folder: Path) -> str:
    source = saved(folder, entry["id"])
    if not source:
        return "NO SOURCE FILE"
    quote = plain(entry["quote"])
    if not quote:
        return "NO QUOTE"
    return "ok" if any(quote in plain(t) for t in text_of(source)) else "NOT LITERAL"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 3 or sys.argv[1] not in ("fetch", "quotes"):
        sys.exit(__doc__)
    work = part_folder(sys.argv[2]) / "storyboard"
    entries = load(work / "evidence.json")
    folder = work / "_work" / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")  # other people's papers do not go into the repository
    if sys.argv[1] == "fetch":
        with ThreadPoolExecutor(12) as pool:
            print("\n".join(pool.map(lambda e: fetch(e, folder), entries)))
        return
    with ThreadPoolExecutor(6) as pool:
        results = list(zip(entries, pool.map(lambda e: quote_result(e, folder), entries)))
    for entry, result in results:
        if result != "ok":
            print(f"{entry['id']}: {result} | {entry['quote'][:90]}")
    good = sum(result == "ok" for _, result in results)
    print(f"{good} of {len(results)} quotes stand literally in their source")
    sys.exit(good != len(results))


if __name__ == "__main__":
    main()
