"""Open the offline deck and capture each requested step twice, 0.5 s apart."""

import argparse
import html
import io
import json
import statistics
import time
from tempfile import TemporaryDirectory
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait


MOTION_RESULT = r"""
const active = document.querySelector('.pilot.active');
const audit = window.MotionAudit;

const canvas = active.querySelector('[data-scene]');
const art = canvas.getBoundingClientRect();
const coverage = JSON.parse(canvas.dataset.importantRegions || '[[0,0,1,1]]');
const important = coverage.map(([left, top, right, bottom]) => ({
    left: art.left + left * art.width, top: art.top + top * art.height,
    right: art.left + right * art.width, bottom: art.top + bottom * art.height,
}));
const words = [...active.querySelectorAll('.assertion-headline, .wayfinding-bar span, .pilot-text p, .hero-title, .hero-text')]
    .filter(node => node.getBoundingClientRect().height && getComputedStyle(node).visibility !== 'hidden'
        && getComputedStyle(node).opacity !== '0')
    .flatMap(node => {
        const range = document.createRange();
        range.selectNodeContents(node);
        return [...range.getClientRects()].filter(rect => rect.width && rect.height)
            .map(rect => ({node, rect}));
    });
const overlap = (a, b) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > 2
    && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 2;
const issues = new Set();
const reading = matchMedia('(max-width: 899px), (max-height: 499px), (max-aspect-ratio: 6/5)').matches;
const isSafe = r => r.left >= -1 && r.right <= innerWidth + 1
    && (reading || (r.top >= -1 && r.bottom <= innerHeight * 0.8 + 2));
for (const [i, {node, rect}] of words.entries()) {
    const text = node.textContent.trim().replace(/\s+/g, ' ');
    if (!isSafe(rect)) issues.add('Words outside safe area: ' + text);
    if (important.some(box => overlap(box, rect))) issues.add('Words over scene: ' + text);
    if (words.slice(0, i).some(prior => prior.node !== node && overlap(prior.rect, rect))) {
        issues.add('Words overlap: ' + text);
    }
}
const controls = active.querySelector('.house-controls')?.getBoundingClientRect();
if (!reading && controls && controls.bottom > innerHeight * 0.9 + 2) {
    issues.add('Controls fall below 90% of the stage');
}
if (!reading && important.some(box => !isSafe(box))) issues.add('Scene artwork outside safe area');
return {
    frames: audit.frames,
    labels: [...audit.issues],
    errors: window.sceneErrors,
    viewport: [innerWidth, innerHeight],
    pageWidth: document.documentElement.scrollWidth,
    layout_issues: [...issues],
    layout: {sceneTop: art.top, sceneRight: art.right, sceneLeft: art.left, sceneBottom: art.bottom},
};
"""


def compare_pairs(output, slide, size, steps, layout, reading):
    width, height = map(int, size.split("x"))
    display_width = min(width, 580)
    display_height = round(height * display_width / width)
    stride = display_height + 20
    sheet = Image.new("RGB", (2 * display_width, len(steps) * stride), "#e6eef7")
    draw = ImageDraw.Draw(sheet)
    crop = (
        round(layout["sceneLeft"]), round(layout["sceneTop"]),
        round(layout["sceneRight"]), min(height, round(layout["sceneBottom"])),
    )
    changes = []
    for row, step in enumerate(steps):
        pair = []
        for col, tag in enumerate("ab"):
            source = output / f"{slide}_{size}_s{step}{tag}.png"
            with Image.open(source) as capture:
                assert capture.size == (width, height), (source, capture.size)
                frame = capture.convert("RGB")
            x, y = col * display_width, row * stride
            label = "Reading view" if reading else f"Step {step}"
            draw.text((x + 6, y + 4), f"{label} / {tag.upper()}", fill="#102b46")
            sheet.paste(frame.resize((display_width, display_height), Image.Resampling.LANCZOS), (x, y + 20))
            pair.append(frame.crop(crop))
        difference = ImageChops.difference(*pair).convert("L")
        changed = sum(difference.histogram()[16:])
        changes.append(round(100 * changed / (difference.width * difference.height), 2))
    sheet.save(output / f"{slide}_{size}_pairs.jpg", quality=90)
    return changes


def save_view(driver, path, width, height, framed):
    if not framed:
        driver.save_screenshot(str(path))
        return
    with Image.open(io.BytesIO(driver.get_screenshot_as_png())) as screenshot:
        screenshot.crop((0, 0, width, height)).save(path)


def capture(driver, url, output, size, slide, steps, frame_page):
    driver.switch_to.default_content()
    driver.get("about:blank")
    width, height = map(int, size.split("x"))
    address = f"{url}?motion-test#/s/{slide}"
    framed = width < 500
    if framed:
        address = html.escape(address, quote=True)
        frame_page.write_text(
            f'<body style="margin:0"><iframe src="{address}" '
            f'style="display:block;border:0;width:{width}px;height:{height}px"></iframe>',
            encoding="utf-8",
        )
        driver.get(frame_page.as_uri())
        WebDriverWait(driver, 10).until(lambda browser: browser.find_elements(By.TAG_NAME, "iframe"))
        driver.switch_to.frame(0)
    else:
        driver.get(address)
    WebDriverWait(driver, 10).until(
        lambda browser: browser.execute_script(
            "return !!document.querySelector('.pilot.active canvas').width && !!window.MotionAudit?.frames.length"
        )
    )
    driver.execute_script(
        "window.sceneErrors = []; addEventListener('error', event => sceneErrors.push(event.message));"
    )
    reading = driver.execute_script("return matchMedia('(max-width: 899px), (max-height: 499px), "
                                    "(max-aspect-ratio: 6/5)').matches")
    driver.execute_async_script("const done=arguments[0]; document.fonts.ready.then(() => done());")
    at = 1
    for step in steps:
        while at < step and not reading:
            driver.find_element(By.TAG_NAME, "body").send_keys(Keys.ARROW_RIGHT)
            at += 1
        delay = 0.88
        if slide == "54f992" and step == 1:
            delay = 0.16
        if slide == "b3e080" and step == 2:
            delay = 1.46
        if not reading and slide in {"f7799d", "00f523", "e092b1", "83cec0", "551d76", "a34e8b", "6a69e8"}:
            delay = 1.15 if step == 1 else 2.4
        time.sleep(delay)
        first = time.perf_counter()
        name = f"{slide}_{size}_s{step}"
        save_view(driver, output / f"{name}a.png", width, height, framed)
        time.sleep(max(0, 0.5 - (time.perf_counter() - first)))
        save_view(driver, output / f"{name}b.png", width, height, framed)

    if reading:
        if framed:
            save_view(driver, output / f"{slide}_{size}_reading.png", width, height, True)
        else:
            driver.get_full_page_screenshot_as_file(str(output / f"{slide}_{size}_reading.png"))
        driver.execute_script("window.scrollTo(0, document.documentElement.scrollHeight)")
        save_view(driver, output / f"{slide}_{size}_reading-end.png", width, height, framed)
        driver.execute_script("window.scrollTo(0, 0)")

    result = driver.execute_script(MOTION_RESULT)
    result.pop("frames")
    layout = result["layout"]
    issues = result["layout_issues"]
    if tuple(result["viewport"]) != tuple(map(int, size.split("x"))):
        issues.append(f"Unexpected viewport {result['viewport']}")
    result["changed_scene_percent"] = compare_pairs(output, slide, size, steps, layout, reading)
    if not any(result["changed_scene_percent"]):
        issues.append("No motion in any captured pair")
    frames = sorted(driver.execute_async_script("""
        const done = arguments[0];
        const audit = window.MotionAudit;
        audit.checkLabels = false;
        audit.frames.length = 0;
        let seen = 0;
        function next() {
            if (++seen >= 100) done(audit.frames);
            else requestAnimationFrame(next);
        }
        requestAnimationFrame(next);
    """))
    result.update({
        "slide": slide,
        "steps": steps,
        "reading": reading,
        "frames": len(frames),
        "draw_ms_median": round(statistics.median(frames), 3),
        "draw_ms_p95": frames[int(0.95 * (len(frames) - 1))],
        "draw_ms_max": frames[-1],
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("size")
    parser.add_argument("slides", nargs="+", help="fingerprint:step,step,...")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    width, height = map(int, args.size.split("x"))
    options = webdriver.FirefoxOptions()
    options.add_argument("-headless")
    options.set_preference("ui.prefersReducedMotion", 0)
    options.set_preference("privacy.reduceTimerPrecision", False)
    driver = webdriver.Firefox(options=options)
    with TemporaryDirectory() as temp_dir:
        frame_page = Path(temp_dir).resolve() / "reading.html"
        results = run_shots(driver, args, width, height, frame_page)

    write_reports(args, results, width)


def run_shots(driver, args, width, height, frame_page):
    try:
        outer_width = max(width, 600) if width < 500 else width
        driver.set_window_size(outer_width, height)
        inner_width, inner_height = driver.execute_script("return [innerWidth, innerHeight]")
        target_width = outer_width if width < 500 else 2 * width - inner_width
        driver.set_window_size(target_width, 2 * height - inner_height)
        results = []
        for spec in args.slides:
            slide, steps = spec.split(":")
            result = capture(driver, args.index.resolve().as_uri(), args.output, args.size, slide,
                             list(map(int, steps.split(","))), frame_page)
            results.append(result)
            print(json.dumps(result, ensure_ascii=True), flush=True)
    finally:
        driver.quit()
    return results


def write_reports(args, results, width):
    report = args.output / f"checks_{args.size}.json"
    prior = json.loads(report.read_text(encoding="utf-8")) if report.exists() else []
    latest = {result["slide"]: result for result in prior + results}
    report.write_text(json.dumps(list(latest.values()), indent=2) + "\n", encoding="utf-8")
    motion_report = args.output / "pair-motion.json"
    changes = json.loads(motion_report.read_text(encoding="utf-8")) if motion_report.exists() else {}
    changes.update({f"{args.size}/{result['slide']}": result["changed_scene_percent"] for result in results})
    motion_report.write_text(json.dumps(changes, indent=2) + "\n", encoding="utf-8")
    if any(
        result["labels"] or result["errors"] or result["layout_issues"] or result["pageWidth"] > width
        for result in results
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
