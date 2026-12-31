"""gemini_scene_queue.py <part> <port,port,..> <id> ... : shared queue, resumable. Per slide: Neon Medium first, then Helium High (lecturer's order). Failed slides go to the end, 3 rounds.
Finished files land in slides/<part>/html/scenes/jobs/<id>/out/ ; log in queue.log"""
import os, shutil, subprocess, sys, threading, time
from collections import deque
from pathlib import Path
HERE = Path(__file__).resolve().parent; PART = sys.argv.pop(1)
H = HERE.parents[3] / 'slides' / PART / 'html/scenes'; os.chdir(H)
ports, todo, lock, left = sys.argv[1].split(','), deque((i, 1) for i in sys.argv[2:]), threading.Lock(), [len(sys.argv) - 2]
NEED = ('scene.svg.js', 'scene.js', 'layout.json')
def say(*a):
    line = time.strftime('%H:%M:%S ') + ' '.join(map(str, a))
    with lock: print(line, flush=True); open('queue.log', 'a', encoding='utf8').write(line + '\n')
def one(port, sid, rnd):
    subprocess.run([sys.executable, str(HERE / 'scene.py'), 'brief', PART, sid], check=True, capture_output=True)
    for engine in ('medium', 'helium'):
        out, t0 = H / f'jobs/{sid}/{engine}_r{rnd}', time.time()
        if out.exists(): out = out.with_name(out.name + time.strftime('_%H%M%S'))
        try:
            p = subprocess.run([sys.executable, str(HERE / 'gemini_scene_job.py'), 'ask', f'jobs/{sid}/prompt.md', str(out), engine], env={**os.environ, 'GEMINI_BRIDGE_PC_PORT': port}, capture_output=True, text=True, encoding='utf8', errors='replace', timeout=1300)
            why = (p.stderr or p.stdout).strip().splitlines()[-1:]
        except subprocess.TimeoutExpired: why = ['time limit']
        subprocess.run([sys.executable, '-c', f'import sys, pathlib; sys.path.insert(0, {str(HERE)!r}); import scene; scene.recover(pathlib.Path({str(out)!r}))'], capture_output=True)
        ok = all((out / n).exists() for n in NEED)
        if ok:   # below the minimum level counts as failed
            c = subprocess.run([sys.executable, str(HERE / 'scene.py'), 'check', str(out), sid], capture_output=True, text=True, encoding='utf8', env={**os.environ, 'PYTHONIOENCODING': 'utf8'})
            if c.returncode: ok = False; (out / 'check.txt').write_text(c.stdout, 'utf8')
        r = next((out / n for n in ('check.txt', '_response.md') if (out / n).exists()), out / 'none')
        say(port, sid, engine, f'round {rnd}', 'OK' if ok else 'failed', f'{time.time() - t0:.0f}s', '' if ok else (r.read_text('utf8')[-160 if r.name == 'check.txt' else 0:][:160].replace('\n', ' ') if r.exists() else str(why)[:120]))
        if ok:
            final = H / f'jobs/{sid}/out'; final.mkdir(exist_ok=True)
            for n in NEED: shutil.copy(out / n, final / n)
            (final / 'made_by.txt').write_text(f'{engine} {out.name}', 'utf8'); return True
def work(port):
    while left[0] > 0:
        with lock: job = todo.popleft() if todo else None
        if not job: time.sleep(5); continue
        try: good = one(port, *job)
        except Exception as e: say(port, job, 'error', e); good = False
        with lock:
            if good or job[1] == 3: left[0] -= 1
            else: todo.append((job[0], job[1] + 1))
ts = [threading.Thread(target=work, args=(p,)) for p in ports]
[t.start() for t in ts]; [t.join() for t in ts]; say('queue finished')
