/* House frame v2.7.0. HouseFrame.mount() builds the header/footer art, the slide number, the TOC and the arrows.
   mount({ stage, headerSvg, footerSvg, slides: [{ label, section, owner, fp }], onSlide(index, fromEnd), onStep(dir), onPlay(), onReplay(), onShowAll() })
   fp is the slide's fixed 6-character id: the address is #/s/<fp>, while the slide shows its position (1, 2, 3). #/slide/3 still opens slide 3.
   Keys: arrows go one step; Shift+Right calls onShowAll (every step at once); Shift+Left calls onReplay (back to the first step).
   onStep(dir) returns true when it used the key for a step inside the slide, false to change slide.
   onSlide runs again when the window switches between stage and reading mode; api.reading() tells which.
   In reading mode show all steps: onStep is not called there.
   Returns { go, step, index, reading, setControls(panel, { pause, replay }), placeControls(panel, strip), setPlaying(bool) }.
   Buttons show an icon only. A deck button: <button type="button" data-icon="step" aria-label="Step one line"></button>; names are in ICONS. */
(() => {
  'use strict';
  const READING = '(max-width: 899px), (max-height: 499px), (max-aspect-ratio: 6/5)'; // same query as house-frame.css
  const ICONS = { // 24x24 line icons
    toc: 'M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01', back: 'M19 12H5M11 6l-6 6 6 6', forward: 'M5 12h14M13 6l6 6-6 6',
    pause: 'M8 5v14M16 5v14', play: 'M7 4l13 8-13 8z', replay: 'M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5',
    step: 'M5 4l10 8-10 8zM20 5v14', breakpoint: 'M5 12a7 7 0 1 0 14 0a7 7 0 1 0-14 0',
  };
  /* Two names ("pause play") put both icons in the button; data-on names the visible one and CSS morphs between them. */
  function fillIcon(button) {
    const names = button.dataset.icon.split(' ');
    if (!button.dataset.on) button.dataset.on = names[0];
    button.innerHTML = names.map((n) => `<svg class="icon icon-${n}" viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[n]}"/></svg>`).join('');
  }
  function mount(o) {
    const { stage, slides } = o, total = slides.length;
    const make = (tag, props, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
    stage.classList.add('house-stage');
    const body = document.body, readingQuery = matchMedia(READING);
    body.insertAdjacentHTML('beforeend', o.headerSvg + o.footerSvg);
    body.querySelectorAll('.house-header-art,.house-footer-art').forEach((n) => n.setAttribute('aria-hidden', 'true'));
    const number = make('span', { className: 'house-number', id: 'slide-number' });
    const iconButton = (id, icon, label, keys) => {
      const b = make('button', { type: 'button', id });
      b.dataset.icon = icon; b.setAttribute('aria-label', label); b.setAttribute('aria-keyshortcuts', keys);
      fillIcon(b);
      return b;
    };
    const tocBtn = iconButton('home', 'toc', 'Contents', 'T');
    const prev = iconButton('prev', 'back', 'Back', 'ArrowLeft'), next = iconButton('next', 'forward', 'Forward', 'ArrowRight');
    tocBtn.setAttribute('aria-controls', 'toc');
    const nav = make('nav', { className: 'house-nav' }, tocBtn, prev, next);
    nav.setAttribute('aria-label', 'Slide navigation');
    const play = iconButton('play', 'pause play', 'Pause', 'Space'), replay = iconButton('reset', 'replay', 'Replay', 'R');
    stage.querySelectorAll('button[data-icon]').forEach(fillIcon);
    body.addEventListener('click', (e) => {
      const b = e.target instanceof Element && e.target.closest('button[data-icon]');
      if (!b) return;
      b.classList.remove('is-clicked'); void b.offsetWidth; b.classList.add('is-clicked'); // restart the click animation
    });
    body.addEventListener('animationend', (e) => { const b = e.target.closest('.is-clicked'); if (b) b.classList.remove('is-clicked'); });
    const controls = make('div', { className: 'house-controls', id: 'anim-controls', hidden: true }, play, replay);
    const toc = make('aside', { className: 'house-toc', id: 'toc', hidden: true }, make('h2', { textContent: 'Contents' }));
    toc.setAttribute('aria-label', 'Contents');
    const hashFor = (i) => (slides[i].fp ? `#/s/${slides[i].fp}` : `#/slide/${i + 1}`);
    let section = null;
    const links = slides.map((s, i) => {
      if (s.section && s.section !== section) toc.append(make('h3', { textContent: section = s.section }));
      const a = make('a', { href: hashFor(i) }, make('span', { textContent: String(i + 1).padStart(2, '0') }), s.label);
      a.addEventListener('click', () => showToc(false));
      toc.append(a);
      return a;
    });
    body.append(number, nav, controls, toc);

    const clamp = (i) => Math.max(0, Math.min(total - 1, i));
    const index = () => {
      const byId = location.hash.match(/^#\/s\/([0-9a-f]+)$/), byNumber = location.hash.match(/^#\/slide\/(\d+)$/);
      if (byId) return Math.max(0, slides.findIndex((s) => s.fp === byId[1]));
      return byNumber ? clamp(+byNumber[1] - 1) : 0;
    };
    let fromEnd = false;
    function showToc(open) {
      toc.hidden = !open; tocBtn.setAttribute('aria-expanded', String(open));
      if (open) { const a = links[index()]; a.focus({ preventScroll: true }); toc.scrollTop = a.offsetTop - toc.clientHeight / 2; }
    }
    function render() {
      const i = index();
      if (location.hash !== hashFor(i)) history.replaceState(null, '', hashFor(i));
      number.textContent = String(i + 1).padStart(2, '0');
      number.setAttribute('aria-label', `Slide ${i + 1} of ${total}`);
      body.classList.toggle('is-owner-slide', !!slides[i].owner);
      links.forEach((a, k) => (k === i ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
      scrollTo(0, 0);
      o.onSlide(i, fromEnd); fromEnd = false;
      prev.disabled = i === 0; next.disabled = false;
    }
    function go(i, end = false) { i = clamp(i); if (i === index()) return; fromEnd = end; location.hash = hashFor(i); }
    function step(dir) { if (readingQuery.matches || !(o.onStep && o.onStep(dir))) go(index() + dir, dir < 0); }
    prev.addEventListener('click', () => step(-1)); next.addEventListener('click', () => step(1));
    tocBtn.addEventListener('click', () => showToc(toc.hidden));
    play.addEventListener('click', () => o.onPlay && o.onPlay()); replay.addEventListener('click', () => o.onReplay && o.onReplay());
    addEventListener('hashchange', render);
    readingQuery.addEventListener('change', render);
    addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const t = e.target instanceof Element ? e.target : document.body, k = e.key;
      if (k === 'Escape') { if (!toc.hidden) { showToc(false); tocBtn.focus(); } return; }
      if (t.closest('input,textarea,select,[contenteditable]')) return;
      const dir = { ArrowRight: 1, PageDown: 1, ArrowLeft: -1, PageUp: -1 }[k];
      if (dir) { e.preventDefault(); if (!e.shiftKey) step(dir); else if (!readingQuery.matches) { if (dir < 0) { if (o.onReplay) o.onReplay(); } else if (o.onShowAll) o.onShowAll(); } return; }
      if (k === 'Home' || k === 'End') { e.preventDefault(); go(k === 'Home' ? 0 : total - 1); return; }
      if (k === ' ' && !t.closest('button,a,summary')) { e.preventDefault(); if (!play.hidden && !controls.hidden) play.click(); else step(1); return; }
      const key = k.toLowerCase();
      if (key === 'r' && !controls.hidden && !replay.hidden) replay.click();
      if (key === 't') showToc(toc.hidden);
      if (key === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    });
    let x0 = null;
    stage.addEventListener('touchstart', (e) => { x0 = e.touches.length === 1 && !e.target.closest('button,a,input,.house-toc,[data-scroll-x]') ? e.touches[0].clientX : null; }, { passive: true });
    stage.addEventListener('touchend', (e) => { if (x0 === null) return; const d = e.changedTouches[0].clientX - x0; x0 = null; if (Math.abs(d) > 48) step(d < 0 ? 1 : -1); }, { passive: true });
    /* Join a control strip to the bottom edge of the panel it controls. The strip moves into the slide, after the panel. */
    const placed = new Map();
    function position(panel, strip) {
      const style = getComputedStyle(panel);
      strip.style.setProperty('--panel-inset', `${parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft)}px`);
      const parent = strip.offsetParent;
      if (!parent) return;
      const p = panel.getBoundingClientRect(), b = parent.getBoundingClientRect();
      strip.style.setProperty('--panel-left', `${p.left - b.left - parent.clientLeft}px`);
      strip.style.setProperty('--panel-bottom', `${p.bottom - b.top - parent.clientTop}px`);
      strip.style.setProperty('--panel-width', `${p.width}px`);
    }
    function placeControls(panel, strip) {
      const old = placed.get(strip);
      if (old) old.classList.remove('has-house-controls');
      placed.set(strip, panel);
      panel.classList.add('has-house-controls');
      if (panel.nextElementSibling !== strip) panel.after(strip);
      position(panel, strip);
    }
    addEventListener('resize', () => placed.forEach(position));
    if (document.fonts) document.fonts.ready.then(() => placed.forEach(position));
    const api = {
      index, go, step, placeControls,
      reading: () => readingQuery.matches,
      /* panel: the element that holds the animation. Without a panel there is nothing to control, so no strip. */
      setControls(panel, { pause = false, replay: r = false } = {}) {
        play.hidden = !pause; replay.hidden = !r; controls.hidden = !panel || !(pause || r);
        if (!controls.hidden) placeControls(panel, controls);
        else if (placed.has(controls)) { placed.get(controls).classList.remove('has-house-controls'); placed.delete(controls); }
      },
      setPlaying(on) { play.setAttribute('aria-label', on ? 'Pause' : 'Play'); play.dataset.on = on ? 'pause' : 'play'; },
    };
    queueMicrotask(render);
    return api;
  }
  window.HouseFrame = { mount };
})();
