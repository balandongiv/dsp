
"""Capture the seven revised scenes offline in Chrome and time their live draws."""
import argparse
import collections
import io
import json
import os
from pathlib import Path
import runpy
import statistics
import time

from PIL import Image, ImageDraw
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait

OUT = Path(__file__).resolve().parent
HTML = OUT.parents[1]
DECK = HTML / "part5_time_series_feature"
CHECK = runpy.run_path(str(HTML / "shoot.py"))["MOTION_RESULT"]
ADDRESSES = ("18f58d", "b3db99", "156b9e", "00f523", "83cec0", "a34e8b", "6a69e8")

PACE = """
const done = arguments[arguments.length - 1];
const audit = window.MotionAudit;
audit.checkLabels = false;
audit.frames.length = 0;
const times = [];
const tick = t => {
    times.push(t);
    if (t - times[0] < 2600) requestAnimationFrame(tick);
    else done({times, draw: audit.frames});
};
requestAnimationFrame(tick);
"""


def pace(driver):
    data = driver.execute_async_script(PACE)
    times = data["times"]
    rolling = collections.deque()
    counts = []
    for stamp in times:
        rolling.append(stamp)
        while stamp - rolling[0] >= 1000:
            rolling.popleft()
        if stamp - times[0] >= 1000:
            counts.append(len(rolling))
    return {
        "fps": round((len(times) - 1) * 1000 / (times[-1] - times[0]), 2),
        "min_rolling_fps": min(counts),
        "p95_draw_ms": statistics.quantiles(data["draw"], n=100)[94],
    }


def capture(driver, fingerprint, mobile):
    width, height = (500, 900) if mobile else (1920, 1080)
    driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
        "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
    })
    driver.get(f"{(DECK / 'index.html').as_uri()}?motion-test#/s/{fingerprint}")
    WebDriverWait(driver, 10).until(
        lambda session: session.execute_script("return window.MotionAudit?.frames.length > 0")
    )
    driver.execute_async_script("const done=arguments[0]; document.fonts.ready.then(() => done());")
    driver.execute_script("window.sceneErrors=[]; addEventListener('error', e=>sceneErrors.push(e.message));")
    layouts, labels, errors = set(), set(), set()
    steps = (1,) if mobile else (1, 2, 3)
    timings = []
    thumb = (384, 216)
    contact = Image.new("RGB", (thumb[0] * 4, (thumb[1] + 18) * len(steps)), "white")
    draw = ImageDraw.Draw(contact)
    for step in steps:
        if step > 1:
            driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ARROW_RIGHT)
        started = time.monotonic()
        delays = (0.12,) if mobile else (0.15, 0.72, 1.55, 2.85)
        for col, delay in enumerate(delays):
            time.sleep(max(0, delay - (time.monotonic() - started)))
            metrics = driver.execute_script(CHECK)
            layouts.update(metrics["layout_issues"])
            labels.update(metrics["labels"])
            errors.update(metrics["errors"])
            if metrics["pageWidth"] > width:
                layouts.add("Horizontal scrolling")
            capture_bytes = driver.get_screenshot_as_png()
            suffix = "mobile" if mobile else f"s{step}_{col + 1}"
            (OUT / f"{fingerprint}_{suffix}.png").write_bytes(capture_bytes)
            if not mobile:
                image = Image.open(io.BytesIO(capture_bytes)).convert("RGB")
                left, top = col * thumb[0], (step - 1) * (thumb[1] + 18)
                draw.text((left + 8, top + 2), f"Step {step} / {delay:.2f}s", fill="black")
                contact.paste(image.resize(thumb, Image.Resampling.LANCZOS), (left, top + 18))
        if not mobile:
            timings.append(pace(driver))
            driver.execute_script("window.MotionAudit.checkLabels = true;")
    if not mobile:
        contact.save(OUT / f"{fingerprint}_frames.jpg", quality=91)
    return {
        "slide": fingerprint,
        "layout": sorted(layouts),
        "labels": sorted(labels),
        "errors": sorted(errors),
        "timings": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobile", action="store_true")
    parser.add_argument("addresses", nargs="*", default=ADDRESSES)
    args = parser.parse_args()
    os.environ["SE_OFFLINE"] = "true"
    driver_exe = Path.home() / ".cache/selenium/chromedriver/win64/159.0.8154.112/chromedriver.exe"
    options = webdriver.ChromeOptions()
    for flag in ("--headless=new", "--disable-background-networking", "--no-first-run",
                 "--no-default-browser-check", "--window-size=1920,1080", "--force-device-scale-factor=1"):
        options.add_argument(flag)
    with webdriver.Chrome(service=Service(str(driver_exe)), options=options) as driver:
        rows = []
        for address in args.addresses:
            row = capture(driver, address, args.mobile)
            rows.append(row)
            print(json.dumps(row), flush=True)
    output = "mobile.json" if args.mobile else "desktop.json"
    report = OUT / output
    previous = json.loads(report.read_text("utf-8")) if report.exists() else []
    latest = {row["slide"]: row for row in previous + rows}
    report.write_text(json.dumps(list(latest.values()), indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
