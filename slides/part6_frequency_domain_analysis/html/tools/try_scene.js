// node try_scene.js <slide-id> ... : draws a scene without a browser and reports errors, still pictures, text outside the canvas, slow frames.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');
const DECK = path.join(__dirname, '../part6_frequency_domain_analysis');
const board = path.join(__dirname, '../../storyboard');
const rows = JSON.parse(fs.readFileSync(fs.existsSync(path.join(board, 'edited.json')) ? path.join(board, 'edited.json') : path.join(board, 'draft.json'), 'utf8')).slides;
const COLOURS = Object.fromEntries([...fs.readFileSync(path.join(DECK, 'css/theme.css'), 'utf8').matchAll(/(--motion-\w+):\s*(#\w+)/g)].map(m => [m[1], m[2]]));

function canvas(w, h, size, log) {
  let m = [1, 0, 0, 1, 0, 0], stack = [], state = {font: `600 ${size}px Inter`, textAlign: 'left', textBaseline: 'alphabetic', globalAlpha: 1};
  const at = (x, y) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
  const mul = (a, b, c, d, e, f) => { m = [m[0] * a + m[2] * b, m[1] * a + m[3] * b, m[0] * c + m[2] * d, m[1] * c + m[3] * d, m[0] * e + m[2] * f + m[4], m[1] * e + m[3] * f + m[5]]; };
  const px = () => parseFloat(/([\d.]+)px/.exec(state.font)?.[1] || size);
  const width = s => String(s).length * px() * 0.56;
  const api = {
    save() { stack.push([m.slice(), {...state}]); }, restore() { const s = stack.pop(); if (s) [m, state] = s; },
    translate: (x, y) => mul(1, 0, 0, 1, x, y), scale: (x, y) => mul(x, 0, 0, y, 0, 0), rotate: a => mul(Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), 0, 0), transform: mul,
    setTransform(a, b, c, d, e, f) { m = typeof a === 'object' ? [a.a, a.b, a.c, a.d, a.e, a.f] : [a, b, c, d, e, f]; }, resetTransform() { m = [1, 0, 0, 1, 0, 0]; }, getTransform: () => ({a: m[0], b: m[1], c: m[2], d: m[3], e: m[4], f: m[5]}),
    measureText: s => ({width: width(s), actualBoundingBoxAscent: px() * 0.74, actualBoundingBoxDescent: px() * 0.2}),
    drawImage(image, x, y, wide, high) {
      const [a, b] = at(x, y), kx = wide / image.width, ky = high / image.height;
      (image.texts || []).forEach(p => (log.boxes ||= []).push([p[0], a + p[1] * kx, b + p[2] * ky, p[3] * kx, p[4] * ky, 1]));
      log.ops.push('I' + [a, b, wide, high].map(Math.round));
    },
    fillText(s, x, y) {
      const wide = width(s), left = state.textAlign === 'center' ? x - wide / 2 : /right|end/.test(state.textAlign) ? x - wide : x, [a, b] = at(left, y), [c] = at(left + wide, y);
      log.ops.push('T' + s + Math.round(a) + ',' + Math.round(b));
      if (state.globalAlpha > 0.3 && String(s).trim()) (log.boxes ||= []).push([String(s), Math.min(a, c), b, Math.abs(c - a), px() * Math.hypot(m[0], m[1])]);
      if (state.globalAlpha > 0.05 && String(s).trim()) { if (Math.min(a, c) < -4 || Math.max(a, c) > w + 4 || b < 0 || b > h) log.out.add(s); if (px() * Math.hypot(m[0], m[1]) < size * 0.93) log.small.add(s); }
    },
    createLinearGradient: () => { throw new Error('gradients are not in the flat style'); }, createRadialGradient: () => { throw new Error('gradients are not in the flat style'); }, createConicGradient: () => { throw new Error('gradients are not in the flat style'); }, createPattern: () => ({}),
    isPointInPath: () => false, getLineDash: () => [], getImageData: (x, y, a, b) => ({data: new Uint8ClampedArray(a * b * 4)}), createImageData: (a, b) => ({data: new Uint8ClampedArray(a * b * 4), width: a, height: b}),
  };
  const ctx = new Proxy(api, {
    get(_, k) {
      if (k in api) return api[k]; if (k in state) return state[k]; if (k === 'canvas') return el;
      return (...args) => { if (args.some(v => typeof v === 'number' && !Number.isFinite(v)) || /^(rect|fillRect|strokeRect|clearRect|arc|moveTo|lineTo|roundRect|ellipse)$/.test(String(k)) && args.slice(0, 2).some(v => typeof v !== 'number')) throw new Error(`${String(k)}(${args}) is not finite`); const n = args.filter(v => typeof v === 'number'); if (n.length > 1) { const [a, b] = at(n[0], n[1]); log.ops.push(String(k) + Math.round(a) + ',' + Math.round(b) + ',' + n.slice(2, 6).map(v => v.toFixed(2))); } };
    },
    set(_, k, v) { if (k === 'shadowBlur' && v > 0 || k === 'filter' && v !== 'none') throw new Error('blur is not in the flat style');
      if (/^(fill|stroke)Style$/.test(k) && typeof v !== 'object' && !/^(#[\da-f]{3,8}$|rgb|hsl|transparent|white|black)/i.test(String(v))) throw new Error(`"${v}" is not a colour for ${k}; the browser would ignore it`);
      state[k] = v; return true; },
  });
  const el = {clientWidth: w, clientHeight: h, width: w, height: h, dataset: {}, style: {}, getContext: () => ctx, addEventListener() {}, removeEventListener() {}, getBoundingClientRect: () => ({left: 0, top: 0, width: w, height: h}), size};
  return el;
}

const scenes = new Map();   // aside: pictures drawn once off the screen, such as axes; their words count when they are placed
const aside = (w, h) => { const log = {ops: [], out: new Set(), small: new Set(), boxes: []}, el = canvas(w, h, 16, log); el.texts = log.boxes; return el; };
const sandbox = {console, Math, performance, setTimeout, clearTimeout, module: undefined, devicePixelRatio: 1, matchMedia: () => ({matches: false, addEventListener() {}}),
  Scene: {register: (id, s) => scenes.set(id, s)}, Path2D: class { constructor() { return new Proxy(this, {get: (t, k) => k in t ? t[k] : () => {}}); } },
  document: {createElement: () => aside(300, 150), documentElement: {}, addEventListener() {}},
  getComputedStyle: el => ({fontSize: (el.size || 16) + 'px', fontFamily: 'Inter', getPropertyValue: k => COLOURS[k] || ''})};
sandbox.OffscreenCanvas = function (w, h) { return aside(w, h); };
sandbox.window = sandbox.self = sandbox.globalThis = sandbox;
vm.createContext(sandbox);
const load = f => vm.runInContext(fs.readFileSync(path.join(DECK, f), 'utf8'), sandbox, {filename: f});
['js/noise-data.js', 'js/motion-kit.js', 'js/dsp-kit.js'].forEach(load);
fs.readdirSync(path.join(DECK, 'js/bodies')).filter(f => f.startsWith('_')).forEach(f => load('js/bodies/' + f));

const pages = fs.readFileSync(path.join(DECK, 'js/slide-content.js'), 'utf8');
const shareOf = id => +(new RegExp(`--share:([\\d.]+)[^>]*data-slide-id=\\\\"${id}\\\\"`).exec(pages)?.[1] || 38);
let failed = 0;
for (const id of process.argv.slice(2)) {
  const row = rows.find(s => s.id === id), bad = [];
  let slowest = 0; const words = new Set();
  try {
    load(`js/bodies/${id}.js`);
    const scene = scenes.get(id);
    if (!scene) throw new Error('no Scene.register for this id');
    for (const [w, h, size, name] of [[Math.round(17.03 * (97.5 - shareOf(id))), 525, 40, 'large'], [342, 260, 14, 'phone']]) {
      const log = {ops: [], out: new Set(), small: new Set()}, el = canvas(w, h, size, log);
      const surface = sandbox.MotionKit.surface(el);
      const values = Object.fromEntries((scene.controls || []).map(c => [c.label, c.value]));
      const panel = {querySelector: q => /canvas/.test(q) ? el : null, querySelectorAll: () => [el]};
      const api = {slide: panel, panel, surface, values, stage: 1, stepStarted: 0, since: 0, reading: () => name === 'phone',
        setValue(label, value) { if (!(label in values)) throw new Error('unknown control ' + label); values[label] = value; }};
      scene.setup?.(api);
      let t = 0;
      const choices = [{}, ...(scene.controls || []).flatMap(c => c.type === 'choice' ? c.options.map(o => ({[c.label]: typeof o === 'object' ? o.value : o})) : [{[c.label]: c.min}, {[c.label]: c.max}])];
      for (let stage = 1; stage <= row.animation.length; stage++) {
        Object.assign(api, {stage, stepStarted: t}); scene.step?.(stage, api);
        const seen = new Set(), clash = new Map();
        for (const since of [0, 0.3, 0.8, 1.5, 2.4, 3.6, 5.1, 7.3, 11.9, 20.2, 33.7]) {
          log.ops.length = 0; log.boxes = []; api.since = since;
          surface.measure(); const began = performance.now(); scene.draw(api, t + since, 0.016); let took = performance.now() - began;
          seen.add(log.ops.join('|')); if (name === 'large') log.boxes.forEach(p => words.add(p[0]));
          log.boxes.forEach((p, i) => log.boxes.slice(i + 1).forEach(q => {
            const over = Math.min(p[1] + p[3], q[1] + q[3]) - Math.max(p[1], q[1]), high = 0.95 * (p[4] + q[4]) / 2 - Math.abs(p[2] - q[2]);
            if (over > -0.12 * p[4] && high > 0.1 * p[4]) { const k = `"${p[0]}" and "${q[0]}"`; clash.set(k, (clash.get(k) || 0) + 1); }
          }));
          for (let again = 0; took > 60 && again < 8; again++) { const start = performance.now(); scene.draw(api, t + since, 0.016); took = Math.min(took, performance.now() - start); }   // other programs may have interrupted the first try
          slowest = Math.max(slowest, took);
        }
        const hit = [...clash].filter(([, n]) => n >= 5).map(([k]) => k);
        if (hit.length) bad.push(`${name}, step ${stage}: text on text: ${hit.slice(0, 4).join('; ')}`);
        if (seen.size < 9) bad.push(`${name}, step ${stage}: only ${seen.size} different pictures at 11 moments; it stands still`);
        t += 34;
      }
      for (const c of choices.slice(1)) { Object.assign(values, c); scene.change?.(api); surface.measure(); scene.draw(api, t, 0.016); }
      scene.dispose?.();
      if (log.out.size) bad.push(`${name}: text outside the canvas: ${[...log.out].slice(0, 5).join(' | ')}`);
      if (log.small.size) bad.push(`${name}: text smaller than the label size: ${[...log.small].slice(0, 5).join(' | ')}`);
    }
  } catch (e) { bad.push(e.stack.split('\n').slice(0, 4).join(' ')); }
  const all = [...words].join(' | ').toLowerCase().replace(/\s+/g, ' ');
  const absent = (row.labels || []).filter(l => !all.includes(l.toLowerCase()));
  if (absent.length) bad.push(`listed labels that never appear: ${absent.join(', ')}`);
  const long = [...words].filter(x => /\d\.\d{5,}/.test(x)); if (long.length) bad.push(`numbers with too many digits: ${long.slice(0, 3).join(', ')}`);
  if (slowest > 60) bad.push(`slowest frame ${slowest.toFixed(0)} ms in this test`);
  console.log(`${bad.length ? 'FAIL' : 'ok  '} ${id}${bad.map(b => '\n       ' + b).join('')}`);
  failed += Boolean(bad.length);
}
process.exit(failed ? 1 : 0);
