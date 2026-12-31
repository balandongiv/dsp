"""One job in its own tab and its own new Gemini chat (gemini_bridge underneath), so several can run at once.
  gemini_job.py ask PROMPT.md OUTDIR [helium|neon]   |   gemini_job.py tabs
The profile is chosen with GEMINI_BRIDGE_PC_PORT. Exit 3: the chat showed only an error or stalled."""
import sys, time, json, pathlib, urllib.request
sys.path.insert(0, r'C:\Users\balan\.claude\skills\gemini-brave-bridge\scripts')  # copy of gemini_job.py with Neon Medium and a longer silence limit
import gemini_bridge as gb
DR = "document.querySelector('button[aria-label=\"Deselect Deep research\"]')"
gb.TARGET, gb.PORT = 'pc', gb.PC_PORT


def pages():
    return [t for t in gb.http_json('/json/list') if t['type'] == 'page' and 'gemini.google.com' in t['url']]


def ask(prompt_file, out, engine='helium', timeout=1150):
    opened = {}

    def new_tab():
        info = gb.http_json('/json/new?https://gemini.google.com/app', method='PUT')
        opened['id'] = info['id']
        tab = gb.Cdp(info['webSocketDebuggerUrl'])
        tab.call('Page.bringToFront')
        tab.call('Emulation.setFocusEmulationEnabled', enabled=True)
        gb.wait_for(lambda: tab.js(f"!!{gb.q('editor')}"), 60, 'the Gemini editor')
        return tab

    neon_ensure = gb.ensure_mode

    def ensure_mode(tab, want=None):
        if tab.js(f"!!{DR}"):
            tab.js(f"{DR}.click()")
            time.sleep(1.5)
        if engine == 'medium':
            return neon_ensure(tab, 'Neon Medium')
        time.sleep(2)
        if not gb.current_mode(tab).strip().endswith('Helium High'):
            gb._menu_click(tab, r"^Everyday help", "model 'Everyday help / Helium'")
            time.sleep(1)
            if not gb.current_mode(tab).strip().endswith('Helium High'):
                gb._menu_click(tab, r"^Thinking level", "'Thinking level'")
                gb._menu_click(tab, r"^High\b", "thinking level 'High'")
            time.sleep(1.5)
        assert gb.current_mode(tab).strip().endswith('Helium High'), 'mode is ' + gb.current_mode(tab)

    def watchdog():
        """End the job soon when the chat only shows a Gemini error (otherwise it would hold a slot until the timeout)."""
        import re, os
        bad = re.compile(r"An error occurred|Can't complete this request|encounter(ed|ing) an error|try again later", re.I)
        js = """(() => { const a = [...document.querySelectorAll('model-response')].pop();
            const busy = !!document.querySelector('button[aria-label*="Stop"]');
            return JSON.stringify([busy, a ? a.innerText.slice(0, 400) : '', !!(a && a.querySelector('pre, code')),
                a ? a.innerText.length : 0, a ? a.innerText.trim().slice(-60) : '']); })()"""
        seen, last, changed = 0, -1, time.time()
        while True:
            time.sleep(12)
            try:
                ws = next(t['webSocketDebuggerUrl'] for t in gb.http_json('/json/list') if t['id'] == opened['id'])
                tab = gb.Cdp(ws); busy, text, code, size, tail = json.loads(tab.js(js)); tab.close()
            except Exception:
                continue
            short = not busy and not code and len(text) < 300 and bad.search(text)
            broken = size >= 300 and re.search(r"An error occurred\s*Try again$", tail)
            seen = seen + 1 if (short or broken) else 0
            if size != last: last, changed = size, time.time()
            stalled = busy and time.time() - changed > 480
            if stalled: text = f'no new text for 8 minutes at {size} characters'
            if seen >= 2 or stalled:
                print('GEMINI ERROR, job ended early:', ' '.join(text.split())[:160], file=sys.stderr, flush=True)
                try: urllib.request.urlopen(f"http://127.0.0.1:{gb.PORT}/json/close/{opened['id']}", timeout=5).read()
                finally: os._exit(3)
    import threading
    threading.Thread(target=watchdog, daemon=True).start()

    send = gb.send
    want = 'Neon Medium' if engine == 'medium' else 'Helium High'

    def safe_send(tab, *a, **k):
        href = tab.js('location.href')
        assert href.rstrip('/').endswith('/app'), f'not a new chat: {href}'
        assert not tab.js(f"!!{DR}"), 'Deep research selected'
        mode = gb.current_mode(tab).strip()
        assert mode.endswith(want), f'mode is {mode}'
        print('pre-send', href, mode, file=sys.stderr, flush=True)
        send(tab, *a, **k)
        time.sleep(4)
        print('chat', tab.js('location.href'), file=sys.stderr, flush=True)

    gb.gemini_tab, gb.send, gb.ensure_mode = new_tab, safe_send, ensure_mode
    sys.argv = ['gemini_bridge', 'ask', '--prompt-file', prompt_file, '--out', out, '--timeout', str(timeout)]
    try:
        return gb.main()
    finally:
        if opened.get('id'):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{gb.PORT}/json/close/{opened['id']}").read()
            except Exception as e:
                print('tab close failed', e, file=sys.stderr)


if __name__ == '__main__':
    if sys.argv[1] == 'tabs':
        print([(t['url'], t['title']) for t in pages()])
    else:
        sys.exit(ask(*sys.argv[2:]))
