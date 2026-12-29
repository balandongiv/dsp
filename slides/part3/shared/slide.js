/* Runtime of one slide file. Slide.start('slide-id') for steps only, or Slide.start('slide-id', { seconds, loop, still, setup, draw, dispose }) for an animation.
   setup(slide): once, may be async (WebGPU). draw(t, slide, dt): paints time t in seconds; dt is 0 after a reset or a slider move. Without seconds it runs on. */
(() => {
  'use strict';
  const READING = matchMedia('(max-width: 899px), (max-height: 499px), (max-aspect-ratio: 6/5)');
  const inside = window.parent !== window, tell = (message) => { if (inside) parent.postMessage(message, '*'); };
  const icon = (name, path) => `<svg class="icon icon-${name}" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
  /* Sharp canvas at every size. Returns true when the size changed. */
  function fitCanvas(canvas) {
    const scale = Math.min(devicePixelRatio || 1, 2), w = Math.max(1, Math.round(canvas.clientWidth * scale)), h = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width === w && canvas.height === h) return false;
    canvas.width = w; canvas.height = h; return true;
  }
  async function start(id, scene = null) {
    const slide = document.querySelector(`[data-slide-id="${id}"]`), panel = slide.querySelector('[data-panel]');
    const parts = [...slide.querySelectorAll('.anim-step')], last = Math.max(0, ...parts.map((p) => +p.dataset.step || 1));
    let at = 0, t = 0, playing = false, active = false, before = 0, ready = !scene, strip = null, play = null;
    const end = () => (scene && scene.seconds) || 0;
    const show = (step) => { at = step; parts.forEach((p) => p.classList.toggle('revealed', (+p.dataset.step || 1) <= at)); };
    const draw = (dt = 0) => { if (scene && ready) scene.draw(t, slide, dt); };
    function setPlaying(on) { playing = on; if (play) { play.setAttribute('aria-label', on ? 'Pause' : 'Play'); play.dataset.on = on ? 'pause' : 'play'; } }
    function toggle() { if (!scene) return; if (!playing && !scene.loop && end() && t >= end()) { t = 0; draw(); } setPlaying(!playing); }
    const first = () => (READING.matches ? last : Math.min(1, last));
    function replay() { show(first()); if (scene) { t = 0; draw(); setPlaying(true); } }
    function all() { show(last); if (scene && end()) { t = end(); draw(); setPlaying(false); } }
    function step(dir) { const to = at + dir; if (READING.matches || to < 1 || to > last) tell({ house: 'edge', dir }); else show(to); }
    function enter(fromEnd) {
      active = true;
      show(fromEnd ? last : first());
      const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
      const finish = fromEnd && !scene?.playOnReturn;
      t = finish ? end() : calm && scene ? scene.still || end() : 0;
      draw();
      place();
      setPlaying(!!scene && !(finish && end()) && !calm);
    }
    function tick(now) {
      const dt = Math.min(.05, (now - before) / 1000); before = now;
      if (active && playing && ready) {
        t += dt;
        if (end() && t >= end()) { if (scene.loop) t %= end(); else { t = end(); setPlaying(false); } }
        draw(dt);
      }
      requestAnimationFrame(tick);
    }
    if (scene && panel) {
      strip = document.createElement('div'); strip.className = 'house-controls';
      strip.innerHTML = `<button type="button" id="play" data-icon="pause play" data-on="pause" aria-label="Pause">${icon('pause', 'M8 5v14M16 5v14')}${icon('play', 'M7 4l13 8-13 8z')}</button><button type="button" id="replay" data-icon="replay" aria-label="Replay">${icon('replay', 'M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5')}</button>`;
      const own = slide.querySelector('.scene-controls'); if (own) strip.append(own);
      panel.classList.add('has-house-controls'); panel.after(strip);
      play = strip.querySelector('#play'); play.addEventListener('click', toggle); strip.querySelector('#replay').addEventListener('click', replay);
      strip.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { b.classList.remove('is-clicked'); void b.offsetWidth; b.classList.add('is-clicked'); } });
    }
    /* Joins the strip to its panel, and lists drawing labels that a phone shows smaller than 12 px. */
    function place() {
      if (strip) {
        const p = panel.getBoundingClientRect(), b = strip.offsetParent ? strip.offsetParent.getBoundingClientRect() : { left: 0, top: 0 };
        Object.entries({ left: p.left - b.left, bottom: p.bottom - b.top, width: p.width, inset: parseFloat(getComputedStyle(panel).paddingLeft) }).forEach(([k, v]) => strip.style.setProperty(`--panel-${k}`, `${v}px`));
        slide.style.setProperty('--strip', READING.matches ? '0px' : `${strip.offsetHeight}px`);
      }
      slide.querySelectorAll('.label-list').forEach((n) => n.remove());
      if (READING.matches) slide.querySelectorAll('.evidence-card > svg').forEach((svg) => {
        const words = new Set([...svg.querySelectorAll('text')].filter((n) => n.getScreenCTM() && parseFloat(getComputedStyle(n).fontSize) * n.getScreenCTM().d < 12).map((n) => n.textContent.trim()).filter(Boolean));
        if (!words.size) return;
        const list = document.createElement('ul'); list.className = 'label-list';
        words.forEach((word) => { const li = document.createElement('li'); li.textContent = word; list.append(li); });
        svg.after(list);
      });
    }
    addEventListener('resize', () => { place(); draw(); });
    READING.addEventListener('change', () => { show(READING.matches ? last : at); place(); draw(); });
    slide.addEventListener('input', () => draw());
    addEventListener('message', (e) => {
      const m = e.data; if (e.source !== parent || !m || !m.house) return;
      if (m.house === 'enter') enter(m.fromEnd);
      if (m.house === 'leave') { active = false; setPlaying(false); }
      if (m.house === 'step') step(m.dir);
      if (m.house === 'all') all();
      if (m.house === 'replay') replay();
      if (m.house === 'toggle') { if (scene) toggle(); else step(1); }
    });
    addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.altKey || e.metaKey || e.target.closest('input,select,textarea')) return;
      if ((e.key === ' ' || e.key === 'Enter') && e.target.closest('button,a')) return;
      if (/^( |Arrow(Left|Right)|Page(Up|Down)|Home|End)$/.test(e.key)) { if (READING.matches && !/Arrow/.test(e.key)) return; e.preventDefault(); }
      if (inside) tell({ house: 'key', key: e.key, shift: e.shiftKey });
      else if (e.key === 'ArrowRight') { if (e.shiftKey) all(); else step(1); } else if (e.key === 'ArrowLeft') { if (e.shiftKey) replay(); else step(-1); } else if (e.key === ' ') toggle();
    });
    let x0 = null, y0 = 0;
    addEventListener('touchstart', (e) => { x0 = e.touches.length === 1 && !e.target.closest('button,a,input,canvas') ? e.touches[0].clientX : null; y0 = e.touches[0].clientY; }, { passive: true });
    addEventListener('touchend', (e) => { if (x0 === null) return; const x = e.changedTouches[0].clientX - x0, y = e.changedTouches[0].clientY - y0; x0 = null; if (Math.abs(x) > 60 && Math.abs(x) > 2 * Math.abs(y)) tell({ house: 'swipe', dir: x < 0 ? 1 : -1 }); }, { passive: true });
    if (scene && scene.dispose) addEventListener('pagehide', () => scene.dispose(slide));
    /* Phone: a table with more than 4 columns becomes one block per row, each value with the name of its column. */
    slide.querySelectorAll('.data-table').forEach((table) => {
      const names = [...table.querySelectorAll('thead th')].map((n) => n.textContent.trim());
      if (names.length < 5 || table.querySelector('[rowspan],[colspan]')) return;
      table.classList.add('is-wide');
      table.querySelectorAll('tbody tr').forEach((row) => [...row.children].forEach((cell, i) => { cell.dataset.label = names[i] || ''; }));
    });
    show(first()); place(); requestAnimationFrame(tick);
    if (inside) tell({ house: 'ready' }); else enter(false);
    if (scene) { try { if (scene.setup) await scene.setup(slide); ready = true; draw(); } catch (error) { console.error('Slide setup failed', error); } }
  }
  window.Slide = { start, fitCanvas };
})();
