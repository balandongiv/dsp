(() => {
  'use strict';
  const READING = '(max-width: 899px), (max-height: 499px), (max-aspect-ratio: 6/5)';
  const ICONS = {
    toc: 'M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01', back: 'M19 12H5M11 6l-6 6 6 6', forward: 'M5 12h14M13 6l6 6-6 6',
    pause: 'M8 5v14M16 5v14', play: 'M7 4l13 8-13 8z', replay: 'M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5',
    step: 'M5 4l10 8-10 8zM20 5v14', breakpoint: 'M5 12a7 7 0 1 0 14 0a7 7 0 1 0-14 0',
  };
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
      b.classList.remove('is-clicked'); void b.offsetWidth; b.classList.add('is-clicked');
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
(() => {
  'use strict';
  const WORDS = ['', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight'];
  const make = (tag, className, ...kids) => { const n = document.createElement(tag); if (className) n.className = className; n.append(...kids); return n; };
  const drawing = (paths) => { const t = document.createElement('template'); t.innerHTML = `<svg class="special-icon" viewBox="0 0 120 120" aria-hidden="true">${paths || ''}</svg>`; return t.content.firstChild; };
  function topicCards(topics, current, starts) {
    const nav = make('nav', 'special-right');
    nav.setAttribute('aria-label', 'Lecture topics');
    nav.style.setProperty('--cols', topics.length <= 4 ? 1 : 2);
    topics.forEach((topic, i) => {
      const state = current === null ? '' : i < current ? 'is-covered' : i === current ? 'is-current' : 'is-future';
      const sign = state === 'is-current' ? make('span', 'special-state', 'Incoming topic') : drawing(topic.icon);
      const head = make('span', 'special-head', String(i + 1).padStart(2, '0') + (state === 'is-covered' ? ' ✓' : ''), sign);
      const card = make('a', `special-topic ${state}`, head, make('span', 'special-name', topic.name));
      if (starts[i]) card.href = starts[i];
      if (state === 'is-current') card.setAttribute('aria-current', 'step');
      if (state === 'is-covered') card.append(make('span', 'sr-only', 'Covered'));
      if (current === null) { card.classList.add('anim-step'); card.dataset.step = i + 1; }
      nav.append(card);
    });
    return nav;
  }
  function buildTopicSlides(slides, topics, lead) {
    if (topics.length < 3 || topics.length > 8) console.error(`HouseDeck: a road map holds 3 to 8 topics, not ${topics.length}. Group the topics.`);
    const starts = topics.map((_, i) => {
      const at = slides.findIndex((s) => s.dataset.kind === 'outline' && +s.dataset.topic === i + 1), fp = at < 0 ? '' : slides[at].dataset.slideFp;
      return at < 0 ? '' : fp ? `#/s/${fp}` : `#/slide/${at + 1}`;
    });
    slides.forEach((slide) => {
      const topic = topics[slide.dataset.topic - 1];
      if (topic) slide.dataset.section = `${slide.dataset.topic}. ${topic.name}`;
      if (slide.dataset.kind === 'roadmap') {
        const title = `${WORDS[topics.length] || topics.length}-topic road map`;
        slide.dataset.title = slide.dataset.title || title;
        const intro = make('section', 'special-intro', make('p', 'special-kicker', 'Lecture outline'), make('h2', '', title));
        if (lead) intro.append(make('p', 'special-lead', lead));
        intro.append(drawing(topics[0].icon));
        slide.append(intro, topicCards(topics, null, starts));
      } else if (slide.dataset.kind === 'outline') {
        slide.dataset.title = slide.dataset.title || `Lecture outline: ${topic.name}`;
        const points = make('ul', 'special-points', ...topic.points.map((p) => make('li', '', p)));
        slide.append(make('section', 'special-intro', make('p', 'special-kicker', 'Lecture outline'), make('h2', '', topic.name), points, drawing(topic.icon)),
          topicCards(topics, slide.dataset.topic - 1, starts));
      }
    });
  }
  window.HouseDeck = { buildTopicSlides };
})();
/* Shell of index.html. Deck.start({ deck, lead, topics, slides: [{ id, title, topic, file }] }).
   With topics it adds the road map after the cover and an outline before the first slide of each topic. */
(() => {
  'use strict';
  /* First 6 characters of SHA-256: the fixed address of a slide. Never write one by hand. */
  function sha6(text) {
    const bytes = [...new TextEncoder().encode(text)], bits = bytes.length * 8, K = [], H = [], w = [];
    const frac = (x) => ((x - Math.floor(x)) * 4294967296) | 0, rot = (x, n) => (x >>> n) | (x << (32 - n));
    for (let n = 2; K.length < 64; n++) { let prime = true; for (let d = 2; d * d <= n; d++) if (n % d === 0) prime = false; if (prime) { if (H.length < 8) H.push(frac(Math.sqrt(n))); K.push(frac(Math.cbrt(n))); } }
    bytes.push(128); while (bytes.length % 64 !== 56) bytes.push(0);
    for (let s = 56; s >= 0; s -= 8) bytes.push(s > 31 ? 0 : (bits >>> s) & 255);
    for (let at = 0; at < bytes.length; at += 64) {
      for (let i = 0; i < 64; i++) {
        if (i < 16) w[i] = (bytes[at + 4 * i] << 24) | (bytes[at + 4 * i + 1] << 16) | (bytes[at + 4 * i + 2] << 8) | (bytes[at + 4 * i + 3]);
        else { const a = w[i - 15], b = w[i - 2]; w[i] = (w[i - 16] + (rot(a, 7) ^ rot(a, 18) ^ (a >>> 3)) + w[i - 7] + (rot(b, 17) ^ rot(b, 19) ^ (b >>> 10))) | 0; }
      }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) {
        const t1 = (h + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0, t2 = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
        h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
      }
      [a, b, c, d, e, f, g, h].forEach((v, i) => { H[i] = (H[i] + v) | 0; });
    }
    return (H[0] >>> 0).toString(16).padStart(8, '0').slice(0, 6);
  }
  const slug = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 50).replace(/-$/, '');
  function start({ deck, lead = '', topics = [], slides: list }) {
    const stage = document.querySelector('.house-stage'), slides = [], frames = new Map();
    const add = (data) => {
      const s = document.createElement('article'); s.className = 'child-slide';
      Object.entries(data).forEach(([k, v]) => { if (v) s.dataset[k] = v; });
      s.dataset.slideFp = sha6(`slide-note-link:v2:${deck}:${data.slideId}`);
      stage.append(s); slides.push(s);
    };
    const content = ({ id, title, topic, file }) => add({ slideId: id, title, topic, file, section: topic ? '' : 'Opening' });
    list.filter((s) => !s.topic || !topics.length).forEach(content);
    if (topics.length) {
      add({ slideId: 'topic-road-map', kind: 'roadmap', section: 'Opening' });
      topics.forEach((topic, i) => { add({ slideId: `outline-${slug(topic.name)}`, kind: 'outline', topic: i + 1 }); list.filter((s) => s.topic === i + 1).forEach(content); });
      HouseDeck.buildTopicSlides(slides, topics, lead);
    }
    let current = 0;
    const send = (i, message) => { const f = frames.get(i); if (f && f.ready) f.node.contentWindow.postMessage(message, '*'); };
    function load(i) {
      if (!slides[i] || !slides[i].dataset.file || frames.has(i)) return;
      const node = document.createElement('iframe');
      node.className = 'slide-frame'; node.title = slides[i].dataset.title; node.src = slides[i].dataset.file;
      frames.set(i, { node, ready: false, fromEnd: false }); document.body.append(node);
    }
    const art = (id) => document.getElementById(id).innerHTML;
    const frame = HouseFrame.mount({
      stage, headerSvg: art('house-header-svg'), footerSvg: art('house-footer-svg'),
      slides: slides.map((s) => ({ label: s.dataset.title, section: s.dataset.section, fp: s.dataset.slideFp })),
      onSlide(i, fromEnd) {
        if (i !== current) send(current, { house: 'leave' });
        current = i;
        [...frames.keys()].forEach((k) => { if (Math.abs(k - i) > 1) { frames.get(k).node.remove(); frames.delete(k); } });
        load(i); load(i + 1); load(i - 1);
        frames.forEach((f, k) => f.node.classList.toggle('is-current', k === i));
        slides.forEach((s, k) => {
          s.classList.toggle('active', k === i && !s.dataset.file);
          if (k === i) s.querySelectorAll('.anim-step').forEach((p) => p.classList.add('revealed'));
        });
        if (frames.has(i)) { frames.get(i).fromEnd = fromEnd; send(i, { house: 'enter', fromEnd }); }
        frame.setControls(null);
      },
      onStep(dir) { const f = frames.get(current); if (!f || !f.ready) return false; send(current, { house: 'step', dir }); return true; },
      onShowAll() { send(current, { house: 'all' }); },
      onReplay() { send(current, { house: 'replay' }); },
    });
    addEventListener('message', (e) => {
      const hit = [...frames].find(([, f]) => f.node.contentWindow === e.source), m = e.data;
      if (!hit || !m || !m.house) return;
      const [i, f] = hit;
      if (m.house === 'ready') { f.ready = true; if (i === current) send(i, { house: 'enter', fromEnd: f.fromEnd }); return; }
      if (i !== current) return;
      if (m.house === 'edge') frame.go(i + m.dir, m.dir < 0);
      if (m.house === 'swipe') frame.step(m.dir);
      if (m.house === 'key') document.body.dispatchEvent(new KeyboardEvent('keydown', { key: m.key, shiftKey: m.shift, bubbles: true }));
    });
    addEventListener('keydown', (e) => {
      const k = e.key.toLowerCase(), message = k === ' ' ? 'toggle' : k === 'r' ? 'replay' : '';
      if (!message || !frames.has(current) || (e.target.closest && e.target.closest('button,a'))) return;
      e.preventDefault(); e.stopImmediatePropagation(); send(current, { house: message });
    }, true);
  }
  window.Deck = { start };
})();
