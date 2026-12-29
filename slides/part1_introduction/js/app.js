const DECK_TITLE=document.title;
const dspStage=document.getElementById('stage');
let frame=null, currentFp='', modalOpener=null;
function applySlideNoteIdentity(page, slide) {
  const root=page;
  root.setAttribute("data-slide-id", slide.slide_id);
  root.setAttribute("data-slide-fp", slide.slide_fp);
  window.SlideNoteIdentity?.label(root);
  // The mark is presentation only, not lecture words: draw it from an attribute so that it is not a text of the slide.
  const mark=root.querySelector(':scope > .slide-fp-label');
  if (mark) { mark.dataset.mark=mark.textContent; mark.textContent=''; }
}
// The five topics: one list feeds the road map, the lecture outlines and the section names (approved take-home messages).
const TOPICS = [
  { name: 'What is DSP & Why?', icon: '<path d="M14 60 Q37 6 60 60 T106 60"/><path d="M37 60 V34 M83 60 V86"/><circle cx="37" cy="33" r="6"/><circle cx="83" cy="87" r="6"/>',
    points: ['DSP turns waves into lists of numbers, so software can clean them; digital math does not drift.'] },
  { name: 'Signals & Properties', icon: '<path d="M12 96 H108 M30 96 V46 M54 96 V26 M78 96 V60 M98 96 V74"/><circle cx="30" cy="42" r="6"/><circle cx="54" cy="22" r="6"/><circle cx="78" cy="56" r="6"/><circle cx="98" cy="70" r="6"/>',
    points: ['x[n] uses integer n.', 'Digital means sampled and quantized.', 'Finite pulses carry energy; forever periodic waves carry power.'] },
  { name: 'Building Blocks', icon: '<path d="M16 100 H104 M24 100 V68 H52 V100 M52 100 V68 H80 V100 M38 68 V36 H66 V68"/>',
    points: ['Impulse, step, exponentials and sinusoids build signals.', 'In discrete time, the fastest oscillation is at ω₀\u00a0=\u00a0π.'] },
  { name: 'Operations & Impulses', icon: '<path d="M18 40 H96 M82 24 L98 40 L82 56 M102 82 H24 M38 66 L22 82 L38 98"/>',
    points: ['x[n − k] delays right, x[−n] mirrors, and any signal is a sum of scaled, shifted impulses.'] },
  { name: 'Myths & Mastery', icon: '<circle cx="60" cy="60" r="44"/><path d="M39 62 L54 77 L83 45"/>',
    points: ['Check the traps: discrete-time is not digital, minus means delay, and not every discrete cosine is periodic.'] },
];
const ROADMAP_LEAD = 'DSP turns waves into lists of numbers.';
// One article per slide.
let topicNumber = 0;
SLIDE_DATA.forEach((s, i) => {
  const page=document.createElement('article');
  page.className='child-slide';
  page.innerHTML=SLIDE_HTML[i];
  const root = page.querySelector(':scope > .house-slide');
  if (root && root.dataset.kind) page.dataset.kind = root.dataset.kind;
  if (root && root.dataset.wholeTable) page.dataset.wholeTable = root.dataset.wholeTable;
  if (root && root.dataset.topicNumber) topicNumber = +root.dataset.topicNumber;
  if (topicNumber) page.dataset.topic = topicNumber;
  if (!page.dataset.topic) page.dataset.section = 'Opening';
  applySlideNoteIdentity(page, s);
  dspStage.append(page);
});
HouseDeck.buildTopicSlides([...dspStage.children], TOPICS, ROADMAP_LEAD);
// Plain integers on the topic cards too; the full words of the old slide follow the road map in reading mode.
dspStage.querySelectorAll('.special-head').forEach(h => { h.firstChild.textContent = h.firstChild.textContent.replace(/^0/, ''); });
dspStage.querySelectorAll('.deck-roadmap-words').forEach(words => words.parentElement.append(words));
if (window.dressTopicCards) window.dressTopicCards(dspStage);

  const $ = id => document.getElementById(id);
  // A stage line and the full sentence it was cut from: the stage shows one, reading mode shows the other.
  const both = (stage, full) => stage === full ? full : `<span class="stage-only">${stage}</span><span class="reading-only">${full}</span>`;
  const caption = (...parts) => parts.map(([stage, full]) => `<span>${both(stage, full)}</span>`).join('');
  // Never "-0.00".
  const fixed = (v, digits) => (Math.abs(v) < 0.5 / 10 ** digits ? 0 : v).toFixed(digits);

  // ==================== CANVAS TEXT ====================
  const printingNow = () => document.documentElement.classList.contains('is-printing');
  const readingNow = () => !!frame && frame.reading() && !printingNow();
  // One stage unit (1% of the 16:9 width) in px, read from the headline of the slide that holds the element.
  const unitOf = el => parseFloat(getComputedStyle(el.closest('.child-slide').querySelector('.assertion-headline')).fontSize) / 3.75;
  const labelSize = ctx => readingNow() ? 13 : 2.09 * unitOf(ctx.canvas);
  function label(ctx, words, x, y, colour, align = 'left', max) {
    ctx.save();
    ctx.fillStyle = colour; ctx.font = `bold ${labelSize(ctx)}px Inter, Arial, sans-serif`; ctx.textAlign = align; ctx.textBaseline = 'middle';
    ctx.fillText(words, x, y, max);
    ctx.restore();
  }

  const topicPosition = key => SLIDE_DATA.findIndex(s => s.slide_fp === key) + 1;
  document.querySelectorAll('[data-reference]').forEach(ref => {
    ref.textContent = topicPosition(ref.dataset.reference);
  });

  function changeVal(id, delta, cb) {
    const el = document.getElementById(id);
    const mn = parseFloat(el.min), mx = parseFloat(el.max), cur = parseFloat(el.value);
    const nxt = Math.round(Math.max(mn, Math.min(mx, cur + delta)) * 100) / 100;
    if (nxt !== cur) { el.value = nxt; cb(); }
  }
  function setupCanvas(canvas) {
    if (!canvas) return null;
    // On paper a canvas is drawn at its layout size (a transform must not scale its labels) and twice as sharp.
    const printing = document.documentElement.classList.contains('is-printing');
    const dpr = printing ? 2 : window.devicePixelRatio || 1;
    const rect = printing ? { width: canvas.clientWidth, height: canvas.clientHeight } : canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    canvas.width = rect.width * dpr; canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d'); ctx.scale(dpr, dpr);
    return { ctx, w: rect.width, h: rect.height };
  }
  function syncSpd(sid, bid) { document.getElementById(bid).innerHTML = `${parseFloat(document.getElementById(sid).value).toFixed(1)}&times;`; }

  // ==================== MODAL ====================
  const modalData = {
    audio: { tag: 'Application 1 • Speech & Audio', title: 'Active Noise Cancellation (ANC) Goal', want: 'Keep your music or quiet peace inside the headphones.', avoid: 'Low-frequency airplane engine roar or cabin hum.', goal: 'An outside mic digitizes the cabin noise; the DSP chip flips its sign in real time (anti-noise) and plays it through the speaker so Noise + Anti-Noise = 0!' },
    ecg: { tag: 'Application 2 • Medical DSP', title: 'ECG / EEG Power-Line Hum Removal Goal', want: 'Clear, undistorted heartbeat spikes (QRS complex) so doctors can spot arrhythmias.', avoid: 'Strong 50 Hz / 60 Hz wall-outlet electrical interference picked up by skin electrodes.', goal: 'A digital notch filter removes only the narrow 50/60 Hz hum without distorting the sharp heartbeat waveform.' },
    telecom: { tag: 'Application 3 • Telecommunications', title: 'Digital Noise Immunity in Wi-Fi & 5G', want: 'Deliver the exact transmitted bit stream (0s and 1s) without errors.', avoid: 'Wireless static, multipath fading, and neighboring radio interference.', goal: 'Because digital receivers only need to decide HIGH (1) vs. LOW (0) around a threshold, moderate noise is completely erased at every repeater!' },
    radar: { tag: 'Application 4 • Radar & Sensing', title: 'Extracting Hidden Radar Echoes', want: 'Measure the exact round-trip travel time (and distance) of a target airplane or storm.', avoid: 'Heavy receiver thermal noise that completely hides the faint returning radio pulse.', goal: 'Digital matched filtering correlates the incoming static with the known transmitted pulse shape, turning buried echoes into sharp, unmistakable peaks!' }
  };
  function openModal(k) {
    const d = modalData[k]; if (!d) return;
    modalOpener = document.activeElement;
    document.getElementById('mTag').textContent = d.tag;
    document.getElementById('mTitle').textContent = d.title;
    document.getElementById('mWant').innerHTML = d.want;
    document.getElementById('mAvoid').innerHTML = d.avoid;
    document.getElementById('mGoal').innerHTML = d.goal;
    const dlg = document.getElementById('detailModal'); if (!dlg.open) dlg.showModal();
  }
  function closeModal() { const dlg = document.getElementById('detailModal'); if (dlg.open) dlg.close(); }

  // ==================== HELPER: STEM PLOT ====================
  function drawStemAxes(ctx, w, h, nMin, nMax, yMax) {
    const F = labelSize(ctx);
    const padL = Math.max(34, F * .8), padR = Math.max(20, F * .8), padT = 22, padB = F * 1.25 + 4, pw = w - padL - padR, ph = h - padT - padB;
    const midY = padT + ph / 2;
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(w - padR, midY); ctx.stroke();
    const xOf = n => padL + ((n - nMin) / (nMax - nMin)) * pw;
    const yOf = v => midY - (v / yMax) * (ph * 0.44);
    // Zero vertical axis if in range
    if (nMin <= 0 && nMax >= 0) {
      ctx.strokeStyle = 'rgba(148,163,184,0.35)'; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(xOf(0), padT); ctx.lineTo(xOf(0), h - padB); ctx.stroke(); ctx.setLineDash([]);
    }
    // Axis numbers, thinned out until they no longer touch.
    ctx.font = `bold ${F}px Inter, Arial, sans-serif`;
    const widest = Math.max(ctx.measureText(String(nMin)).width, ctx.measureText(String(nMax)).width);
    const step = [1, 2, 4, 5, 10].find(s => s * pw / (nMax - nMin) >= widest + F * .35) || 10;
    for (let n = nMin; n <= nMax; n++) if (n % step === 0) label(ctx, String(n), xOf(n), h - F * .65, '#415975', 'center');
    return { xOf, yOf, midY, padL, padT };
  }
  function drawStem(ctx, x, midY, y, col, r = 4.5, lw = 2.4) {
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(x, midY); ctx.lineTo(x, y); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }

  // ==================== WHY LEARN DSP DEMO ====================
  function updateP2() {
    const c = parseInt($('p2Clean').value, 10), rest = ((100 - c) / 100).toFixed(2);
    $('p2Badge').textContent = `DSP: ${c}%`;
    $('p2EqMain').innerHTML = `y[n] = Signal[n] + <strong style="color:${c===100?'#00694e':'#b42332'}">${rest}</strong> &middot; Noise[n]`;
    $('p2EqSub').textContent = c === 0 ? 'Raw digitized recording: heavy static hides the clean wave.' : (c === 100 ? 'Full DSP cleanup: pure signal recovered cleanly in software!' : `DSP removed ${c}% of the unwanted interference.`);
    $('p2DynEffect').innerHTML = c === 100 ? `<strong>Right now (100% DSP):</strong> <span class="is-good">Crystal clear!</span> Same hardware—just software math!` : `<strong>Right now (${c}% DSP):</strong> Drag the slider to <strong>100%</strong> to watch software erase the noise!`;
    drawP2();
  }
  function drawP2() {
    const res = setupCanvas($('canvasP2')); if (!res) return;
    const { ctx, w, h } = res, c = parseInt($('p2Clean').value, 10), rem = (100 - c) / 100;
    ctx.clearRect(0, 0, w, h);
    const padX = 20, midY = h * 0.54, amp = h * 0.32, pw = w - padX * 2;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = c === 100 ? '#00694e' : '#155ea5'; ctx.lineWidth = 2.4; ctx.beginPath();
    for (let i = 0; i <= 180; i++) {
      const r = i / 180, sig = Math.sin(r * Math.PI * 4), noi = 0.55 * Math.sin(r * Math.PI * 43) + 0.35 * Math.cos(r * Math.PI * 67);
      const x = padX + r * pw, y = midY - (sig + rem * noi) * amp * 0.65;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    $('p2Caption').innerHTML = caption([`Noise remaining: ${100 - c}%`, `Noise Remaining: ${100 - c}%`], c === 100 ? ['Pure signal ✓', 'Pure Signal Recovered ✓'] : ['Noisy signal', 'Noisy Digitized Signal']);
  }

  // ==================== ANIMATED REAL-WORLD APPS () ====================
  const appState = {
    a1: { play: true, t: 0, tr: [true, true, true], ov: false },
    a2: { play: true, t: 0, tr: [true, true, true], ov: false },
    a3: { play: true, t: 0 },
    a4: { play: true, t: 0 }
  };
  function syncTrBtns(k) {
    const s = appState[k], cls = k === 'a1' ? ['signal_tracks__toggle--interference','signal_tracks__toggle--selected','signal_tracks__toggle--input'] : ['signal_tracks__toggle--input','signal_tracks__toggle--interference','signal_tracks__toggle--selected'];
    for (let i = 0; i < 3; i++) document.getElementById(`${k}T${i}`).className = (!s.ov && s.tr[i]) ? ('signal_tracks__toggle ' + cls[i]) : 'signal_tracks__toggle';
    document.getElementById(`${k}Ov`).className = s.ov ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
    for (let i = 0; i < 3; i++) document.getElementById(`${k}T${i}`).setAttribute('aria-pressed', String(!s.ov && s.tr[i]));
    document.getElementById(`${k}Ov`).setAttribute('aria-pressed', String(s.ov));
  }
  function toggleTr(k, i) {
    const s = appState[k];
    if (s.ov) { s.ov = false; s.tr = [false, false, false]; s.tr[i] = true; }
    else { s.tr[i] = !s.tr[i]; if (!s.tr.some(Boolean)) s.tr[i] = true; }
    syncTrBtns(k); if (k === 'a1') drawApp1(); else drawApp2();
  }
  function toggleOv(k) { appState[k].ov = !appState[k].ov; syncTrBtns(k); if (k === 'a1') drawApp1(); else drawApp2(); }

  // Audio ANC (house frame v2). Wave functions, colours and movement are unchanged; only the layout of the canvas and the words differ.
  function updateApp1() {
    const p = parseInt(document.getElementById('app1Anc').value, 10), g = p / 100, inv = p ? `&minus;${p}%` : '0%';
    document.getElementById('app1EqMain').innerHTML = `Ear[n] = Noise[n] + (${p > 0 ? '&minus;' : ''}${g.toFixed(2)} &middot; Noise[n]) = <strong style="color:${p===100?'#00694e':'#894800'}">${(1-g).toFixed(2)} &middot; Noise[n]</strong>`;
    document.getElementById('app1EqSub').textContent = p === 100 ? 'Exact destructive interference — cabin roar drops to flat silence!' : `Anti-noise cancels ${p}% of the engine wave.`;
    document.getElementById('app1DynMix').innerHTML = `<strong>Anti-Noise Gain (${p}%):</strong> Generating inverted wave at <strong>${inv}</strong> strength.`;
    document.getElementById('app1DynRes').innerHTML = p === 100 ? `<strong>Result:</strong> <span class="is-good">FLAT ZERO!</span> Complete noise cancellation!` : `<strong>Result:</strong> ${100 - p}% of the roar still reaches your ear.`;
    document.getElementById('app1Caption').innerHTML = `<span>ANC strength: ${p}%</span>` + (p === 100 ? `<span class="stage-only">Remaining noise: 0%</span><span class="reading-only">Silence Achieved ✓</span>` : `<span>Remaining noise: ${100 - p}%</span>`);
    drawApp1();
  }
  // Every track has its own label band above its wave, so no curve can cross a label.
  function drawApp1() {
    const res = setupCanvas(document.getElementById('canvasApp1')); if (!res) return;
    const { ctx, w, h } = res, p = parseInt(document.getElementById('app1Anc').value, 10), g = p / 100, s = appState.a1;
    const font = frame && frame.reading() && !document.documentElement.classList.contains('is-printing') ? Math.max(12.5, Math.min(h * 0.055, w * 0.04)) : h * 0.102, band = font * 1.22, gap = 4;
    const inv = p ? `−${p}%` : '0%';
    ctx.clearRect(0, 0, w, h);
    const noiseFn = r => Math.sin(r * Math.PI * 6 - s.t * 4) * 0.7 + Math.sin(r * Math.PI * 10 - s.t * 6) * 0.3;
    function box(y0, bh, title, col) {
      const mid = y0 + band + (bh - band) / 2, amp = (bh - band) / 2 - 3;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#d5e4f5'; ctx.lineWidth = 1; ctx.fillRect(0.5, y0, w - 1, bh); ctx.strokeRect(0.5, y0, w - 1, bh);
      ctx.strokeStyle = '#e5effa'; ctx.beginPath(); ctx.moveTo(0.5, mid); ctx.lineTo(w - 0.5, mid); ctx.stroke();
      ctx.fillStyle = col; ctx.font = `bold ${font}px Inter, Arial, sans-serif`; ctx.textBaseline = 'middle'; ctx.fillText(title, 8, y0 + band / 2 + 1, w - 16);
      return { mid, amp };
    }
    function wave(b, col, mul) {
      ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
      for (let i = 0; i <= 180; i++) { const r = i / 180, x = 6 + r * (w - 12), y = b.mid - noiseFn(r) * mul * b.amp; i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
      ctx.stroke();
    }
    if (s.ov) {
      const b = box(0.5, h - 2, 'Red: cabin noise | Blue: anti-noise', '#155ea5');
      wave(b, '#b42332', 1); wave(b, '#155ea5', -g);
    } else {
      const act = [0, 1, 2].filter(i => s.tr[i]), bh = (h - 2 - gap * (act.length - 1)) / act.length;
      act.forEach((tr, idx) => {
        const cfg = [
          { t: '1. Airplane engine noise', c: '#b42332', m: 1 },
          { t: `2. DSP anti-noise (${inv})`, c: '#155ea5', m: -g },
          { t: `3. What your ear hears (${100 - p}%)`, c: '#00694e', m: 1 - g }
        ][tr];
        wave(box(0.5 + idx * (bh + gap), bh, cfg.t, cfg.c), cfg.c, cfg.m);
      });
    }
  }

  // Medical ECG
  function ecgWave(phase) {
    const p = ((phase % 1) + 1) % 1;
    let v = 0.12 * Math.exp(-Math.pow((p - 0.18) / 0.035, 2));
    v -= 0.18 * Math.exp(-Math.pow((p - 0.32) / 0.014, 2));
    v += 1.00 * Math.exp(-Math.pow((p - 0.36) / 0.016, 2));
    v -= 0.28 * Math.exp(-Math.pow((p - 0.40) / 0.015, 2));
    v += 0.26 * Math.exp(-Math.pow((p - 0.60) / 0.055, 2));
    return v;
  }
  function updateApp2() {
    const f = parseInt($('app2Filt').value, 10);
    $('app2Badge').textContent = `Filter: ${f}%`;
    $('app2EqMain').innerHTML = `ECG<sub>out</sub>[n] = Heart[n] + <strong style="color:${f===100?'#00694e':'#b42332'}">${((100-f)/100).toFixed(2)}</strong> &middot; Hum<sub>50Hz</sub>[n]`;
    $('app2EqSub').textContent = f === 100 ? '50/60 Hz wall-outlet hum completely stripped—QRS heartbeat spikes are razor sharp!' : 'Power-line static makes it hard for doctors to read the heartbeat.';
    $('app2DynFilt').innerHTML = `<strong>Digital Notch Filter (${f}%):</strong> Removing ${f}% of the 50/60 Hz power hum.`;
    $('app2DynRes').innerHTML = f === 100 ? `<strong>Doctor's Screen:</strong> <span class="is-good">Clean clinical ECG!</span>` : `<strong>Doctor's Screen:</strong> Still fuzzy—push filter to 100%!`;
    drawApp2();
  }
  function drawApp2() {
    const res = setupCanvas($('canvasApp2')); if (!res) return;
    const { ctx, w, h } = res, rem = (100 - parseInt($('app2Filt').value, 10)) / 100, s = appState.a2;
    ctx.clearRect(0, 0, w, h);
    const band = labelSize(ctx) * 1.22, gap = 4;
    const hum = r => 0.48 * Math.sin(r * Math.PI * 56 - s.t * 16);
    // Every track has its own label band above its wave, so no curve can cross a label.
    function box(y0, bh, title, col) {
      const wave = bh - band - 4, mid = y0 + band + wave * 0.66, amp = wave * 0.43;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#e5effa'; ctx.lineWidth = 1; ctx.fillRect(0.5, y0, w - 1, bh); ctx.strokeRect(0.5, y0, w - 1, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.beginPath(); ctx.moveTo(0.5, mid); ctx.lineTo(w - 0.5, mid); ctx.stroke();
      label(ctx, title, 8, y0 + band / 2 + 1, col, 'left', w - 16);
      return { mid, amp };
    }
    function trace(b, col, mul, width) {
      ctx.strokeStyle = col; ctx.lineWidth = width; ctx.beginPath();
      for (let i = 0; i <= 260; i++) { const r = i/260, x = 6+r*(w-12), v = ecgWave(r*2.4 - s.t*0.35) + mul*hum(r); i===0?ctx.moveTo(x,b.mid-v*b.amp):ctx.lineTo(x,b.mid-v*b.amp); }
      ctx.stroke();
    }
    if (s.ov) {
      const b = box(0.5, h - 2, 'Green: true heartbeat | Blue: DSP output', '#155ea5');
      trace(b, 'rgba(52,211,153,0.7)', 0, 2); trace(b, '#155ea5', rem, 2);
    } else {
      const act = [0, 1, 2].filter(i => s.tr[i]), bh = (h - 2 - gap * (act.length - 1)) / act.length;
      act.forEach((tr, idx) => {
        const cfg = [
          { t: '1. True heartbeat (ECG)', c: '#00694e', m: 0 },
          { t: '2. Raw skin electrode (50/60 Hz hum)', c: '#b42332', m: 1 },
          { t: `3. DSP notch output (${Math.round((1-rem)*100)}% cleaned)`, c: '#155ea5', m: rem }
        ][tr];
        trace(box(0.5 + idx * (bh + gap), bh, cfg.t, cfg.c), cfg.c, cfg.m, tr === 1 ? 1.5 : 2.1);
      });
    }
    const done = Math.round((1-rem)*100);
    $('app2Caption').innerHTML = caption([`Hum removed: ${done}%`, `50/60 Hz Hum Removed: ${done}%`], rem === 0 ? ['Sharp QRS ✓', 'Razor-Sharp QRS Heartbeat ✓'] : ['Static present', 'Power-Line Static Present']);
  }

  // Telecom
  const telecomBits = [1, 0, 1, 1, 0, 1, 0, 0];
  function updateApp3() {
    const n = parseInt($('app3Noise').value, 10);
    $('app3Badge').textContent = `Noise: ${n}%`;
    const ok = n < 45;
    $('app3EqMain').innerHTML = ok
      ? both(`Recovered bits = <strong style="color:#00694e">[ 1, 0, 1, 1, 0, 1, 0, 0 ]</strong>`, `Recovered Bits = <strong style="color:#00694e">[ 1, 0, 1, 1, 0, 1, 0, 0 ] &mdash; 100% SPOTLESS!</strong>`)
      : both(`<strong style="color:#894800">Near the limit: need error correction!</strong>`, `Heavy Noise (${n}%): <strong style="color:#894800">Approaching Threshold Limit (Need Error-Correction!)</strong>`);
    $('app3EqSub').textContent = `Decision Rule: Sample > 0.5 → Bit 1 | Sample ≤ 0.5 → Bit 0.`;
    $('app3DynNoise').innerHTML = `<strong>Channel Interference (${n}%):</strong> Noise shakes the analog waveform permanently.`;
    $('app3DynRes').innerHTML = ok ? `<strong>Digital Advantage:</strong> Threshold detector erases 100% of the noise and rebuilds perfect 0s &amp; 1s!` : `<strong>Limit Reached:</strong> When noise exceeds 50%, bits can flip—so 5G adds error-correcting codes!`;
    drawApp3();
  }
  function drawApp3() {
    const res = setupCanvas($('canvasApp3')); if (!res) return;
    const { ctx, w, h } = res, nAmt = parseInt($('app3Noise').value, 10) / 100, t = appState.a3.t;
    ctx.clearRect(0, 0, w, h);
    const F = labelSize(ctx), band = F * 1.25, h1 = (h - 6) / 2, yTop = 0.5, yBot = h - h1 - 0.5;
    const noise = i => Math.sin(i * 1.7 + t * 14) * Math.cos(i * 0.9 - t * 9) * nAmt * 0.95;
    const clamp = v => Math.max(-0.2, Math.min(1.2, v));
    // One decision per bit, taken from the sample in the middle of that bit of the drawn waveform (threshold 0.5).
    const bits = telecomBits.map((bit, k) => clamp(bit + noise(25 * k + 12)) > 0.5 ? 1 : 0);
    const right = bits.filter((b, k) => b === telecomBits[k]).length, pct = Math.round(nAmt * 100);
    // Top: noisy received signal and the 0.5 threshold, below its label band.
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1;
    ctx.fillRect(0.5, yTop, w - 1, h1); ctx.strokeRect(0.5, yTop, w - 1, h1);
    label(ctx, '1. Noisy signal (Brown dashed = 0.5)', 8, yTop + band / 2, '#b42332', 'left', w - 16);
    const unit = (h1 - band - 6) / 1.4, base1 = yTop + h1 - 3 - 0.2 * unit, thY = base1 - 0.5 * unit;
    ctx.strokeStyle = '#894800'; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(0.5, thY); ctx.lineTo(w - 0.5, thY); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, bit = telecomBits[Math.min(7, Math.floor(r * 8))], val = clamp(bit + noise(i));
      const x = 6 + r * (w - 12), y = base1 - val * unit;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Bottom: regenerated digital bits, with the digits in their own band.
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#00694e'; ctx.lineWidth = 1;
    ctx.fillRect(0.5, yBot, w - 1, h1); ctx.strokeRect(0.5, yBot, w - 1, h1);
    label(ctx, '2. Regenerated digital bits', 8, yBot + band / 2, '#00694e', 'left', w - 16);
    const base2 = yBot + h1 - band - 4, hi2 = yBot + band + 6;
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const x1 = 6 + (i / 8) * (w - 12), x2 = 6 + ((i + 1) / 8) * (w - 12), y = bits[i] ? hi2 : base2;
      if (i === 0) ctx.moveTo(x1, y); else ctx.lineTo(x1, y);
      ctx.lineTo(x2, y);
    }
    ctx.stroke();
    for (let i = 0; i < 8; i++) label(ctx, String(bits[i]), 6 + ((i + .5) / 8) * (w - 12), yBot + h1 - band / 2, '#243f5d', 'center');
    $('app3Caption').innerHTML = caption([`Noise: ${pct}%`, `Channel Noise: ${pct}%`],
      pct >= 45 ? [`${right}/8 bits, near the limit!`, `${right}/8 bits, near the limit!`] : [`${right}/8 bits recovered ✓`, `Digital Output: ${right}/8 Bits Cleanly Recovered ✓`]);
  }

  // Radar
  function updateApp4() {
    const d = parseInt($('app4Range').value, 10);
    const tMs = ((2 * d) / 300).toFixed(2);
    $('app4Badge').textContent = `Range: ${d} km`;
    $('app4EqMain').innerHTML = `Echo ${both('delay', 'Delay')} t = (2 &times; ${d} km) / (300 km/ms) = <strong style="color:#00694e">${tMs} ms</strong>`;
    $('app4EqSub').textContent = `DSP matched filter turns the invisible echo at ${tMs} ms into a sharp detection spike!`;
    $('app4DynDist').innerHTML = `<strong>Target Distance (${d} km):</strong> Radio echo returns after <strong>${tMs} ms</strong>.`;
    $('app4DynRes').innerHTML = `<strong>DSP Win:</strong> Even though Track 1 looks like pure static, Track 2 pinpoints <strong>${d} km</strong> accurately!`;
    drawApp4();
  }
  function drawApp4() {
    const res = setupCanvas($('canvasApp4')); if (!res) return;
    const { ctx, w, h } = res, d = parseInt($('app4Range').value, 10), t = appState.a4.t;
    ctx.clearRect(0, 0, w, h);
    const F = labelSize(ctx), band = F * 1.25, h1 = (h - 6) / 2, y1 = 0.5, y2 = h - h1 - 0.5, posR = d / 135, pw = w - 1;
    // Top: raw noisy antenna return
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.fillRect(0.5, y1, pw, h1); ctx.strokeRect(0.5, y1, pw, h1);
    label(ctx, '1. Raw antenna (echo buried in static)', 8, y1 + band / 2, '#b42332', 'left', w - 16);
    const amp = (h1 - band - 6) / 2 / 0.82, m1 = y1 + band + (h1 - band) / 2;
    ctx.strokeStyle = '#415975'; ctx.lineWidth = 1.4; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, echo = 0.28 * Math.exp(-Math.pow((r - posR) / 0.025, 2));
      const stat = 0.52 * Math.sin(i * 2.3 + t * 18) * Math.cos(i * 1.4 - t * 11);
      const x = 6 + r * (w - 12), y = m1 - (echo + stat) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Bottom: DSP matched filter output
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#00694e'; ctx.lineWidth = 1; ctx.fillRect(0.5, y2, pw, h1); ctx.strokeRect(0.5, y2, pw, h1);
    label(ctx, `2. DSP matched filter → lock at ${d} km`, 8, y2 + band / 2, '#00694e', 'left', w - 16);
    const b2 = y2 + h1 - 6, scale = (h1 - band - 14) / 0.93;
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.4; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, peak = Math.exp(-Math.pow((r - posR) / 0.018, 2));
      const ripple = 0.08 * Math.abs(Math.sin(i * 1.9 + t * 8));
      const x = 6 + r * (w - 12), y = b2 - (peak * 0.85 + ripple) * scale;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(6 + posR * (w - 12), b2 - 0.85 * scale, 5, 0, Math.PI * 2); ctx.fill();
    const ms = ((2*d)/300).toFixed(2);
    $('app4Caption').innerHTML = caption([`Range: ${d} km`, `Target Range: ${d} km`], [`Echo: ${ms} ms, locked ✓`, `Echo Delay: ${ms} ms — Locked ✓`]);
  }

  // ==================== 5-STAGE DSP PIPELINE ====================
  let pipeStage = 0;
  const pipeInfo = [
    { p: '<strong>Stage 1 — Anti-Aliasing Filter (Analog Lowpass):</strong> Removes ultra-fast interference frequencies BEFORE sampling so they cannot disguise themselves as fake slow waves.', d: 'Because aliasing happens irreversibly inside the ADC, this analog "bouncer at the door" MUST sit physically in front of the ADC chip.', ex: '<strong>Example:</strong> Blocks ultrasonic >20 kHz hiss before a 44.1 kHz audio ADC.',
      sp: "<strong>Stage 1 — Anti-Aliasing Filter:</strong> Removes ultra-fast frequencies BEFORE sampling.",
      sx: "<strong>Example:</strong> Blocks >20 kHz hiss before a 44.1 kHz audio ADC."
    },
    { p: '<strong>Stage 2 — Analog-to-Digital Converter (ADC):</strong> Converts the continuous voltage into a discrete list of rounded binary numbers <em>x[n]</em>.', d: 'Performs two jobs: <strong>Sampling</strong> (taking snapshots every T_s seconds) and <strong>Quantization</strong> (rounding each height to finite digital bit levels).', ex: '<strong>Example:</strong> A 16-bit audio ADC snaps 44,100 times/sec and maps voltage to 65,536 levels.',
      sp: "<strong>Stage 2 — ADC:</strong> Voltage → rounded numbers <em>x[n]</em>: Sampling + Quantization.",
      sx: "<strong>Example:</strong> 16-bit audio: 44,100 snaps/sec, 65,536 levels."
    },
    { p: '<strong>Stage 3 — Digital Signal Processor (DSP):</strong> Runs software math on the numbers <em>x[n]</em> to produce clean/enhanced numbers <em>y[n]</em>.', d: 'Can be a microcontroller, smartphone CPU, FPGA, or Python script. Because it is pure math, you can change the filter just by updating code!', ex: '<strong>Example:</strong> Active noise cancellation, ECG 50/60 Hz notch filter, MP3 compression.',
      sp: "<strong>Stage 3 — DSP:</strong> Runs software math: <em>x[n]</em> → <em>y[n]</em>.",
      sx: "<strong>Example:</strong> Noise cancellation, ECG notch filter, MP3."
    },
    { p: '<strong>Stage 4 — Digital-to-Analog Converter (DAC):</strong> Turns processed numbers <em>y[n]</em> back into a continuous-time staircase electrical voltage.', d: 'Each number in memory is held as a flat voltage step for one clock tick T_s, creating a blocky staircase approximation of the wave.', ex: '<strong>Example:</strong> Your phone\'s headphone DAC converting Spotify numbers into speaker voltage.',
      sp: "<strong>Stage 4 — DAC:</strong> Turns numbers <em>y[n]</em> back into a staircase voltage.",
      sx: "<strong>Example:</strong> Your phone's headphone DAC."
    },
    { p: '<strong>Stage 5 — Reconstruction (Smoothing) Filter:</strong> An analog lowpass filter that polishes the sharp corners off the DAC staircase.', d: 'Removes the artificial high-frequency stair-step edges so the final analog wave sent to your speaker or actuator is silky smooth.', ex: '<strong>Example:</strong> Ensures crisp, natural-sounding audio instead of harsh digital buzz.',
      sp: "<strong>Stage 5 — Reconstruction Filter:</strong> Polishes the sharp corners off the DAC staircase.",
      sx: "<strong>Example:</strong> Crisp audio instead of harsh digital buzz."
    }
  ];
  function selectPipe(i) {
    pipeStage = i;
    for (let k = 0; k < 5; k++) { $('pipe' + k).classList.toggle('is-selected', k === i); $('pipe' + k).setAttribute('aria-current', String(k === i)); }
    const sub = text => text.replace(/T_s/g, 'T<sub>s</sub>');
    $('pipePurpose').innerHTML = both(sub(pipeInfo[i].sp), sub(pipeInfo[i].p));
    $('pipeDetail').classList.add('reading-only');
    $('pipeDetail').innerHTML = '<span class="reading-only">' + sub(pipeInfo[i].d) + '</span>';
    $('pipeExample').innerHTML = both(sub(pipeInfo[i].sx), sub(pipeInfo[i].ex));
  }

  // ==================== DIGITAL VS ANALOG DRIFT ====================
  function updateP8() {
    const temp = parseInt($('p8Temp').value, 10);
    const drift = ((temp - 25) / 60) * 18, pct = drift ? '−' + drift.toFixed(1) : '0.0';
    const analogFc = Math.round(500 * (1 - drift / 100));
    $('p8Badge').innerHTML = `Temp: ${temp}&deg;C`;
    $('p8EqMain').innerHTML = `Analog Cutoff: <strong>${analogFc} Hz</strong> &nbsp;|&nbsp; Digital Cutoff: <strong>500.00 Hz (Exact!)</strong>`;
    $('p8EqSub').textContent = `At ${temp}°C, analog resistor/capacitor tolerances shift cutoff by ${pct}%, while digital math stays locked at 500 Hz!`;
    $('p8DynDrift').innerHTML = temp === 25 ? `<strong>Fresh at 25&deg;C:</strong> Both start at 500 Hz—now heat up the room!` : `<strong>At ${temp}&deg;C:</strong> Analog drifted to <span class="is-warn">${analogFc} Hz</span>; Digital is still <span class="is-good">500.00 Hz</span>!`;
    drawP8();
  }
  function drawP8() {
    const res = setupCanvas($('canvasP8')); if (!res) return;
    const { ctx, w, h } = res, temp = parseInt($('p8Temp').value, 10);
    const drift = ((temp - 25) / 60) * 18, pct = drift ? '−' + drift.toFixed(1) : '0.0';
    const analogFc = 500 * (1 - drift / 100);
    ctx.clearRect(0, 0, w, h);
    const F = labelSize(ctx), line = F * 1.18;
    const gx = 12, gw = w - 24, gt = line * 4 + 12, gb = h - 8, gh = gb - gt;
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(gx, gt); ctx.lineTo(gx, gb); ctx.lineTo(gx + gw, gb); ctx.stroke();
    const curve = (fc, colour, width) => {
      ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
      for (let i = 0; i <= 160; i++) {
        const f = (i / 160) * 1000, mag = 1 / Math.sqrt(1 + Math.pow(f / fc, 10));
        const x = gx + (f / 1000) * gw, y = gb - mag * gh;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    curve(500, '#00694e', 2.8);                                             // digital: rock solid at 500 Hz
    ctx.setLineDash([6, 4]); curve(analogFc, '#b42332', 2.4); ctx.setLineDash([]); // analog: drifts left with temperature
    // Legend above the plot, with a sample of each line.
    const sample = (y, colour, dash) => { ctx.strokeStyle = colour; ctx.lineWidth = 3.4; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(gx, y); ctx.lineTo(gx + F, y); ctx.stroke(); ctx.setLineDash([]); };
    const tx = gx + F * 1.3;
    sample(line * .55, '#00694e', []); label(ctx, 'Digital: 500 Hz', tx, line * .55, '#00694e'); label(ctx, 'drift 0.0%', tx, line * 1.55, '#00694e');
    sample(line * 2.55, '#b42332', [6, 4]); label(ctx, `Analog: ${Math.round(analogFc)} Hz`, tx, line * 2.55, '#b42332'); label(ctx, `drift ${pct}%`, tx, line * 3.55, '#b42332');
    $('p8Caption').innerHTML = `<span>Temp: ${temp}°C</span><span>Digital Drift: 0.0% | Analog Drift: ${pct}%</span><span>Green Solid = Digital DSP (Locked at 500 Hz)</span><span>Red Dashed = Analog Circuit (Drifted to ${Math.round(analogFc)} Hz)</span>`;
  }

  // ==================== x(t) vs x[n] ====================
  function updateP9() {
    const n = parseInt($('p9N').value, 10);
    const val = Math.sin(2 * Math.PI * 0.1 * n);
    $('p9Badge').textContent = `n = ${n}`;
    $('p9EqMain').innerHTML = `${both('x[n] = x(n &middot; T<sub>s</sub>), ', '')}x[${n}] = x(${n} ms) = <strong style="color:#894800">${fixed(val, 2)}</strong>`;
    $('p9EqSub').textContent = `Square brackets x[${n}] pull sample #${n} directly from the continuous curve x(t).`;
    $('p9DynVal').innerHTML = `<strong>Inspecting n = ${n}:</strong> At time <em>t = ${n} ms</em>, the stored sequence value is <strong>x[${n}] = ${fixed(val, 2)}</strong>.`;
    $('p9DynNote').innerHTML = `<strong>Key Rule:</strong> Notice <em>n</em> only jumps in whole integers (0, 1, 2&hellip;)—never decimals!`;
    drawP9();
  }
  function drawP9() {
    const res = setupCanvas($('canvasP9')); if (!res) return;
    const { ctx, w, h } = res, curN = parseInt($('p9N').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 10, 1.25);
    ctx.strokeStyle = 'rgba(56,189,248,0.45)'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 140; i++) { const n = (i / 140) * 10, x = xOf(n), y = yOf(Math.sin(2 * Math.PI * 0.1 * n)); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
    for (let n = 0; n <= 10; n++) {
      const v = Math.sin(2 * Math.PI * 0.1 * n), isC = n === curN;
      drawStem(ctx, xOf(n), midY, yOf(v), isC ? '#894800' : '#00694e', isC ? 6.5 : 4.2, isC ? 3.4 : 2);
    }
    const x = fixed(Math.sin(2*Math.PI*0.1*curN), 3);
    $('p9Caption').innerHTML = caption([`T<sub>s</sub> = 1 ms, n = ${curN}`, `Integer Index n = ${curN}`], [`x[${curN}] = ${x}`, `x[${curN}] = ${x}`]);
  }

  // ==================== ANALOG, DISCRETE, DIGITAL ====================
  let p10Mode = 'analog';
  function setP10Mode(m) {
    p10Mode = m;
    [['p10BtnA', 'analog'], ['p10BtnD', 'discrete'], ['p10BtnDig', 'digital']].forEach(([id, mode]) => $(id).setAttribute('aria-pressed', String(m === mode)));
    updateP10();
  }
  function updateP10() {
    const bits = parseInt($('p10Bits').value, 10), lvls = Math.pow(2, bits);
    $('p10BitTxt').textContent = `${bits}-bit`;
    if (p10Mode === 'analog') {
      $('p10EqMain').innerHTML = both(`<strong>Analog:</strong> smooth x(t) in BOTH time &amp; amplitude.`, `<strong>Continuous-Time (Analog):</strong> Smooth x(t) in BOTH time &amp; amplitude.`);
      $('p10EqSub').textContent = 'Infinite precision along both the horizontal (time) and vertical (height) axes.';
      $('p10DynMode').innerHTML = `<strong>Viewing Analog:</strong> Smooth blue curve with no gaps and no rounding steps.`;
    } else if (p10Mode === 'discrete') {
      $('p10EqMain').innerHTML = both(`<strong>Discrete-time:</strong> integer n, exact heights!`, `<strong>Discrete-Time (Sampled):</strong> Integer n, but <em>exact</em> continuous heights!`);
      $('p10EqSub').textContent = 'Time is chopped into snapshots, but amplitudes have NOT been rounded yet.';
      $('p10DynMode').innerHTML = `<strong>Viewing Discrete-Time:</strong> Green stems sit right on the exact curve heights.`;
    } else {
      $('p10EqMain').innerHTML = both(`<strong>Digital (${bits}-bit = ${lvls} levels):</strong> sampled + quantized!`, `<strong>Digital (${bits}-bit = ${lvls} levels):</strong> Sampled in time + Quantized in height!`);
      $('p10EqSub').textContent = `Every dot is snapped to the nearest of ${lvls} horizontal grid levels (small rounding error!).`;
      $('p10DynMode').innerHTML = `<strong>Viewing Digital (${bits}-bit):</strong> Brown dots snap to ${lvls} grid levels—try sliding Bits up to 4!`;
    }
    drawP10();
  }
  function drawP10() {
    const res = setupCanvas($('canvasP10')); if (!res) return;
    const { ctx, w, h } = res, bits = parseInt($('p10Bits').value, 10), lvls = Math.pow(2, bits);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY, padL } = drawStemAxes(ctx, w, h, 0, 12, 1.2);
    if (p10Mode === 'digital') {
      ctx.strokeStyle = 'rgba(251,191,36,0.22)'; ctx.lineWidth = 1;
      for (let l = 0; l < lvls; l++) {
        const qv = -1 + (2 * l) / (lvls - 1);
        ctx.beginPath(); ctx.moveTo(padL, yOf(qv)); ctx.lineTo(w - 20, yOf(qv)); ctx.stroke();
      }
    }
    ctx.strokeStyle = p10Mode === 'analog' ? '#155ea5' : 'rgba(56,189,248,0.3)'; ctx.lineWidth = p10Mode === 'analog' ? 2.8 : 1.5; ctx.beginPath();
    for (let i = 0; i <= 160; i++) { const n = (i / 160) * 12, v = Math.sin(2 * Math.PI * (n / 12)); i === 0 ? ctx.moveTo(xOf(n), yOf(v)) : ctx.lineTo(xOf(n), yOf(v)); }
    ctx.stroke();
    if (p10Mode !== 'analog') {
      for (let n = 0; n <= 12; n++) {
        let v = Math.sin(2 * Math.PI * (n / 12));
        if (p10Mode === 'digital') {
          const step = 2 / (lvls - 1);
          v = Math.round((v + 1) / step) * step - 1;
        }
        drawStem(ctx, xOf(n), midY, yOf(v), p10Mode === 'digital' ? '#894800' : '#00694e', 4.6, 2.2);
      }
    }
    const M = p10Mode.toUpperCase();
    $('p10Caption').innerHTML = caption([`Mode: ${M}`, `Mode: ${M}`], p10Mode === 'digital' ? [`${bits}-bit (${lvls} levels)`, `${bits}-bit (${lvls} Amplitude Levels)`] : ['Exact amplitude', 'Exact Continuous Amplitude']);
  }

  // ==================== DETERMINISTIC VS RANDOM ====================
  let p11Rand = Array.from({ length: 25 }, () => (Math.random() * 2 - 1));
  function reseedP11() { p11Rand = Array.from({ length: 25 }, () => (Math.random() * 2 - 1)); drawP11(); }
  function updateP11() {
    const p = parseInt($('p11Noise').value, 10), r = p / 100;
    $('p11Badge').textContent = `Noise: ${p}%`;
    $('p11EqMain').innerHTML = `x[n] = ${(1-r).toFixed(2)} &middot; cos(0.2&pi;n) + <strong style="color:${p>0?'#894800':'#00694e'}">${r.toFixed(2)} &middot; Random[n]</strong>`;
    $('p11EqSub').textContent = p === 0 ? '100% Deterministic: exact formula predicts every future sample!' : (p === 100 ? '100% Random: impossible to predict the next dot—click Re-Roll Noise!' : 'Mixed Signal: predictable pattern buried in random chance.');
    $('p11DynMix').innerHTML = `<strong>Current Blend:</strong> ${100 - p}% Deterministic + ${p}% Random.`;
    $('p11DynRes').innerHTML = p === 0 ? `<strong>Predictable:</strong> You can calculate x[1000] right now!` : `<strong>Unpredictable:</strong> Only statistics (mean, variance) describe the random part!`;
    drawP11();
  }
  function drawP11() {
    const res = setupCanvas($('canvasP11')); if (!res) return;
    const { ctx, w, h } = res, r = parseInt($('p11Noise').value, 10) / 100;
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 20, 1.3);
    for (let n = 0; n <= 20; n++) {
      const v = (1 - r) * Math.cos(0.2 * Math.PI * n) + r * p11Rand[n];
      drawStem(ctx, xOf(n), midY, yOf(v), r === 0 ? '#00694e' : (r === 1 ? '#b42332' : '#155ea5'), 4, 2);
    }
    $('p11Caption').innerHTML = `<span>Deterministic: ${Math.round((1-r)*100)}%</span><span>Random: ${Math.round(r*100)}%</span>`;
  }

  // ==================== PERIODIC VS APERIODIC ====================
  let p12Case = 0;
  function setP12Case(c) {
    p12Case = c;
    [0, 1, 2].forEach(i => $('p12B' + i).setAttribute('aria-pressed', String(i === c)));
    const info = [
      { eq: ['ω₀/(2π) = (π/4)/(2π) = 1/8 → <strong style="color:#00694e">PERIODIC, N = 8</strong>', 'ω₀/(2π) = (π/4)/(2π) = 1/8 (Rational!) → <strong style="color:#00694e">PERIODIC, N = 8</strong>'], sub: 'Pattern repeats identically every 8 samples: x[n + 8] = x[n].', chk: '<strong>Check:</strong> Brown dots mark identical peaks at n = 0, 8, 16!', res: '<strong>Verdict:</strong> <span class="is-good">Periodic!</span>' },
      { eq: ['ω₀/(2π) = (π/3)/(2π) = 1/6 → <strong style="color:#00694e">PERIODIC, N = 6</strong>', 'ω₀/(2π) = (π/3)/(2π) = 1/6 (Rational!) → <strong style="color:#00694e">PERIODIC, N = 6</strong>'], sub: 'Pattern repeats identically every 6 samples: x[n + 6] = x[n].', chk: '<strong>Check:</strong> Brown dots mark identical peaks at n = 0, 6, 12, 18!', res: '<strong>Verdict:</strong> <span class="is-good">Periodic!</span>' },
      { eq: ['ω₀/(2π) = 1/(2π) ≈ 0.15915… → <strong style="color:#b42332">APERIODIC!</strong>', 'ω₀/(2π) = 1/(2π) ≈ 0.15915… (Irrational!) → <strong style="color:#b42332">APERIODIC!</strong>'], sub: 'No integer N satisfies 1·N = 2πk, so the heights NEVER repeat!', chk: '<strong>Check:</strong> Look closely—no later sample ever returns to +1.000!', res: '<strong>Verdict:</strong> <span class="is-warn">Aperiodic!</span>' }
    ][c];
    $('p12EqMain').innerHTML = both(...info.eq);
    $('p12EqSub').textContent = info.sub;
    $('p12DynChk').innerHTML = info.chk;
    $('p12DynRes').innerHTML = info.res;
    drawP12();
  }
  function drawP12() {
    const res = setupCanvas($('canvasP12')); if (!res) return;
    const { ctx, w, h } = res, w0 = [Math.PI / 4, Math.PI / 3, 1][p12Case], N = [8, 6, 0][p12Case];
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 18, 1.25);
    for (let n = 0; n <= 18; n++) {
      const v = Math.cos(w0 * n), isPer = N > 0 && n % N === 0;
      drawStem(ctx, xOf(n), midY, yOf(v), isPer ? '#894800' : (N > 0 ? '#00694e' : '#b42332'), isPer ? 5.8 : 4, 2.2);
    }
    $('p12Caption').innerHTML = N > 0 ? caption([`Period N = ${N}`, `Fundamental Period N = ${N}`], [`x[n + ${N}] = x[n] ✓`, `x[n + ${N}] = x[n] ✓`]) : caption(['No integer period!', 'No Integer Period Exists!'], ['Aperiodic', 'Aperiodic Sequence']);
  }

  // ==================== ENERGY E PROGRESSIVE SLIDER ====================
  const p13Seq = [2, -1, 3, -2, 1, -1];
  function updateP13() {
    const N = parseInt($('p13N').value, 10);
    $('p13Badge').textContent = `N = ${N}`;
    let terms = [], sum = 0;
    for (let i = 0; i < N; i++) {
      const v = p13Seq[i]; sum += v * v;
      terms.push(`(${v})²`);
    }
    $('p13EqMain').innerHTML = `E = ${terms.join(' + ')} = <strong style="color:#00694e">${sum}</strong>`;
    $('p13EqSub').textContent = `Last added sample: x[${N - 1}] = ${p13Seq[N - 1]} → adds (${p13Seq[N - 1]})² = +${p13Seq[N - 1] ** 2} to Energy!`;
    $('p13DynTerm').innerHTML = `<strong>Including ${N} Sample${N>1?'s':''}:</strong> Latest bar <em>x[${N-1}] = ${p13Seq[N-1]}</em> contributes <strong>+${p13Seq[N-1]**2}</strong>.`;
    $('p13DynTot').innerHTML = `<strong>Running Total Energy:</strong> <span class="is-good">E = ${sum}</span> (always positive and growing!).`;
    drawP13();
  }
  function drawP13() {
    const res = setupCanvas($('canvasP13')); if (!res) return;
    const { ctx, w, h } = res, N = parseInt($('p13N').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 5, 3.6), F = labelSize(ctx);
    for (let i = 0; i < 6; i++) {
      const inc = i < N, col = inc ? (i === N - 1 ? '#894800' : '#00694e') : '#b6cbe1';
      drawStem(ctx, xOf(i), midY, yOf(p13Seq[i]), col, inc ? 5.5 : 3.5, inc ? 3 : 1.5);
      if (inc) label(ctx, `+${p13Seq[i]**2}`, xOf(i), p13Seq[i] >= 0 ? yOf(p13Seq[i]) - 6 - F * .55 : yOf(p13Seq[i]) + 6 + F * .55, '#894800', 'center');
    }
    const total = p13Seq.slice(0,N).reduce((a,b)=>a+b*b,0);
    $('p13Caption').innerHTML = caption([`n = 0 .. ${N - 1}`, `Samples Summed: n = 0 .. ${N - 1}`], [`Total E = ${total}`, `Total Energy E = ${total}`]);
  }

  // ==================== ENERGY VS POWER ====================
  let p14Mode = 'energy';
  function setP14Mode(m) {
    p14Mode = m;
    $('p14BtnE').setAttribute('aria-pressed', String(m === 'energy'));
    $('p14BtnP').setAttribute('aria-pressed', String(m === 'power'));
    if (m === 'energy') {
      $('p14EqMain').innerHTML = both(`<strong style="color:#00694e">E = 1² + 2² + 2² + 1² = 10</strong>, P = 10 / &infin; = <strong>0</strong>`, `Finite Pulse: <strong style="color:#00694e">E = 1² + 2² + 2² + 1² = 10</strong> &nbsp;|&nbsp; P = 10 / &infin; = <strong>0</strong>`);
      $('p14EqSub').textContent = 'Dies out to zero outside n = 0..3 → Classic ENERGY SIGNAL!';
      $('p14DynType').innerHTML = `<strong>Classification:</strong> <span class="is-good">Energy Signal</span> (0 &lt; E &lt; &infin;, P = 0).`;
      $('p14DynCalc').innerHTML = `<strong>Why P = 0:</strong> Spreading finite energy (10) across infinite time averages to zero!`;
    } else {
      $('p14EqMain').innerHTML = both(`Square wave (&plusmn;2): E = &infin;, <strong style="color:#894800">P = (2² + (&minus;2)²)/2 = 4</strong>`, `Forever Square Wave (&plusmn;2): E = &infin; &nbsp;|&nbsp; <strong style="color:#894800">P = (2² + (&minus;2)²)/2 = 4</strong>`);
      $('p14EqSub').textContent = 'Repeats forever with amplitude ±2 → Classic POWER SIGNAL!';
      $('p14DynType').innerHTML = `<strong>Classification:</strong> <span class="is-warn">Power Signal</span> (E = &infin;, 0 &lt; P &lt; &infin;).`;
      $('p14DynCalc').innerHTML = `<strong>Steady Strength:</strong> Every single sample delivers 2² = <strong>4</strong> units of average power!`;
    }
    drawP14();
  }
  function drawP14() {
    const res = setupCanvas($('canvasP14')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 10, 2.6);
    const pulse = { 0: 1, 1: 2, 2: 2, 3: 1 };
    for (let n = -4; n <= 10; n++) {
      const v = p14Mode === 'energy' ? (pulse[n] || 0) : (n % 2 === 0 ? 2 : -2);
      drawStem(ctx, xOf(n), midY, yOf(v), p14Mode === 'energy' ? (v ? '#00694e' : '#7994ae') : '#894800', 4.5, 2.4);
    }
    $('p14Caption').innerHTML = p14Mode === 'energy' ? `<span>Energy Signal: E = 10, P = 0</span>` : `<span>${both('Power Signal: E = ∞, P = 4', 'Power Signal: E = ∞, Average Power P = 4')}</span>`;
  }

  // ==================== UNIT IMPULSE delta[n - k] ====================
  function updateP16() {
    const k = parseInt($('p16K').value, 10);
    const expr = k === 0 ? '&delta;[n]' : (k > 0 ? `&delta;[n &minus; ${k}]` : `&delta;[n + ${Math.abs(k)}]`);
    $('p16Badge').textContent = `k = ${k}`;
    $('p16EqMain').innerHTML = `x[n] = <strong style="color:#894800">${expr}</strong> &rArr; 1 at <strong>n = ${k}</strong>, 0 everywhere else!`;
    $('p16EqSub').textContent = `Inside the bracket equals zero when n = ${k}.`;
    $('p16DynPos').innerHTML = `<strong>Spike Location:</strong> Single stem of height <strong>1</strong> sits at <strong>n = ${k}</strong>.`;
    $('p16DynJob').innerHTML = `<strong>Sifting Property:</strong> Multiplying any signal by ${expr} plucks out ONLY the value at <em>n = ${k}</em>!`;
    drawP16();
  }
  function drawP16() {
    const res = setupCanvas($('canvasP16')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt($('p16K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -5, 5, 1.35);
    for (let n = -5; n <= 5; n++) drawStem(ctx, xOf(n), midY, yOf(n === k ? 1 : 0), n === k ? '#894800' : '#7994ae', n === k ? 6 : 3.5, n === k ? 3.2 : 1.5);
    $('p16Caption').innerHTML = caption([`Impulse at n = ${k}`, `Unit Impulse at n = ${k}`], ['Height 1, E = 1', 'Height = 1, Energy E = 1']);
  }

  // ==================== UNIT STEP u[n - k] ====================
  function updateP17() {
    const k = parseInt($('p17K').value, 10);
    const expr = k === 0 ? 'u[n]' : (k > 0 ? `u[n &minus; ${k}]` : `u[n + ${Math.abs(k)}]`);
    $('p17Badge').textContent = `k = ${k}`;
    $('p17EqMain').innerHTML = `x[n] = <strong style="color:#00694e">${expr}</strong> &rArr; 1 for <strong>n &ge; ${k}</strong>, 0 for n &lt; ${k}`;
    $('p17EqSub').textContent = `Switch flips ON at n = ${k} and stays at 1 forever.`;
    $('p17DynPos').innerHTML = `<strong>Switch-On Time:</strong> Turns ON at <strong>n = ${k}</strong>.`;
    $('p17DynJob').innerHTML = `<strong>Power Signal:</strong> Since it stays 1 forever, E = &infin; and Average Power P = 0.5!`;
    drawP17();
  }
  function drawP17() {
    const res = setupCanvas($('canvasP17')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt($('p17K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 7, 1.35);
    for (let n = -4; n <= 7; n++) drawStem(ctx, xOf(n), midY, yOf(n >= k ? 1 : 0), n >= k ? '#00694e' : '#7994ae', n >= k ? 5 : 3.2, 2.5);
    $('p17Caption').innerHTML = caption([`ON at n = ${k}`, `Unit Step Turning ON at n = ${k}`], [`1 for n ≥ ${k}`, `0 for n < ${k} | 1 for n ≥ ${k}`]);
  }

  // ==================== REAL EXPONENTIALS a^n u[n] ====================
  function updateP18() {
    const a = parseFloat($('p18A').value);
    $('p18Badge').textContent = `a = ${a.toFixed(1).replace('-', '−')}`;
    const vals = [0, 1, 2, 3, 4].map(n => fixed(Math.pow(a, n), 2));
    $('p18EqMain').innerHTML = `x[0..4] = [ <strong>${vals.join(', ')}</strong> ]`;
    const absA = Math.abs(a);
    let desc = '';
    if (absA < 1 && a > 0) desc = 'Smooth Exponential Decay (Stable, Finite Energy!)';
    else if (absA < 1 && a < 0) desc = 'Alternating Decay (Flips +/- while shrinking to 0!)';
    else if (absA === 0) desc = 'Single impulse at n = 0 (0⁰ = 1, then all zeros!)';
    else if (a === 1) desc = 'Constant Unit Step u[n] (1, 1, 1, 1…)';
    else if (a === -1) desc = 'Constant Alternating (+1, −1, +1, −1…)';
    else if (a > 1) desc = 'Unstable Exponential Growth (Explodes upward!)';
    else desc = 'Unstable Alternating Growth (Explodes +/-!)';
    $('p18EqSub').textContent = desc;
    $('p18DynBeh').innerHTML = `<strong>Behavior (a = ${a.toFixed(1)}):</strong> <span class="${absA>1?'is-warn':'is-good'}">${desc}</span>`;
    drawP18();
  }
  function drawP18() {
    const res = setupCanvas($('canvasP18')); if (!res) return;
    const { ctx, w, h } = res, a = parseFloat($('p18A').value);
    ctx.clearRect(0, 0, w, h);
    const maxV = Math.max(1.5, Math.min(6, Math.pow(Math.abs(a), 8)));
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -2, 8, maxV);
    for (let n = -2; n <= 8; n++) {
      const v = n < 0 ? 0 : Math.max(-maxV, Math.min(maxV, Math.pow(a, n)));
      drawStem(ctx, xOf(n), midY, yOf(v), n < 0 ? '#7994ae' : (Math.abs(a) > 1 ? '#b42332' : '#155ea5'), 4.5, 2.4);
    }
    const shown = a.toFixed(1).replace('-', '−');
    $('p18Caption').innerHTML = caption([`Base a = ${shown}`, `Base a = ${a.toFixed(1)}`], Math.abs(a) < 1 ? ['Stable decay ✓', 'Stable Decay ✓'] : (Math.abs(a) === 1 ? ['Constant amplitude', 'Constant Amplitude'] : ['Unstable growth!', 'Unstable Growth!']));
  }

  // ==================== COMPLEX EXPONENTIAL SPINNING ARROW ====================
  function updateP19() {
    const n = parseInt($('p19N').value, 10), ang = (n * Math.PI) / 4;
    const re = fixed(Math.cos(ang), 2), im = fixed(Math.sin(ang), 2);
    $('p19Badge').textContent = `n = ${n}`;
    $('p19EqMain').innerHTML = `e<sup>j(${n}&pi;/4)</sup> = <strong style="color:#155ea5">${re}</strong> + j(<strong style="color:#00694e">${im}</strong>)`;
    $('p19EqSub').textContent = `Angle = ${n * 45}° | Radius = √(${re}² + ${im}²) = 1.00 (Always on the unit circle!).`;
    $('p19DynAng').innerHTML = `<strong>At Step n = ${n}:</strong> Clock hand points to <strong>${n * 45}&deg;</strong>.`;
    $('p19DynProj').innerHTML = `<strong>Shadows:</strong> Real (cos) = <span class="is-key">${re}</span> | Imag (sin) = <span class="is-good">${im}</span>.`;
    drawP19();
  }
  function drawP19() {
    const res = setupCanvas($('canvasP19')); if (!res) return;
    const { ctx, w, h } = res, n = parseInt($('p19N').value, 10), ang = (n * Math.PI) / 4;
    ctx.clearRect(0, 0, w, h);
    const F = labelSize(ctx), band = F * 1.3;
    const R = Math.max(20, Math.min(w * 0.19, (h - 2 * band) / 2 - 14)), cx = w * 0.25, cy = h / 2;
    // Unit circle
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R - 14, cy); ctx.lineTo(cx + R + 14, cy); ctx.moveTo(cx, cy - R - 14); ctx.lineTo(cx, cy + R + 14); ctx.stroke();
    const px = cx + Math.cos(ang) * R, py = cy - Math.sin(ang) * R;
    // Projections
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(px, cy); ctx.stroke();
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(px, cy); ctx.lineTo(px, py); ctx.stroke();
    // Arrow
    ctx.strokeStyle = '#894800'; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(px, py); ctx.stroke();
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
    // The names stand in bands above and below the drawings, away from every line.
    label(ctx, 'Imag (sin)', cx, band / 2, '#415975', 'center'); label(ctx, 'Real (cos)', cx, h - band / 2, '#415975', 'center');
    // Right side: real cos wave stems
    const rx = w * 0.53, rw = w * 0.44, rmid = cy;
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(rx, rmid); ctx.lineTo(rx + rw, rmid); ctx.stroke();
    label(ctx, 'Real: cos(πn/4)', rx + rw / 2, band / 2, '#155ea5', 'center');
    for (let k = 0; k <= 8; k++) {
      const sx = rx + (k / 8) * rw, sy = rmid - Math.cos(k * Math.PI / 4) * (R * 0.85);
      drawStem(ctx, sx, rmid, sy, k === n ? '#894800' : '#155ea5', k === n ? 5.5 : 3.6, 2);
    }
    $('p19Caption').innerHTML = caption([`Angle = ${n * 45}°`, `Angle = ${n * 45}°`], ['Radius = 1.00', 'Unit Circle Radius = 1.00']);
  }

  // ==================== DISCRETE-TIME SINUSOIDS ====================
  function updateP20() {
    const wMult = parseFloat($('p20W').value), alias = (2 - wMult).toFixed(2);
    $('p20Badge').innerHTML = `&omega;<sub>0</sub> = ${wMult.toFixed(2)}&pi;`;
    $('p20EqMain').innerHTML = `x[n] = cos(${wMult.toFixed(2)}&pi; n)`;
    let note = '';
    if (wMult === 0) note = 'DC Flat Line: 1, 1, 1, 1… (Zero oscillation!)';
    else if (wMult === 1) note = 'FASTEST POSSIBLE DISCRETE WAVE: +1, −1, +1, −1…!';
    else if (wMult < 1) note = `Oscillating faster as ω₀ approaches π!`;
    else note = `PAST π! Visually slows down — matches ${alias}π identically!`;
    $('p20EqSub').textContent = note;
    $('p20DynFreq').innerHTML = `<strong>Current &omega;<sub>0</sub> = ${wMult.toFixed(2)}&pi;:</strong> ${wMult===1?'Maximum speed (+1, &minus;1 flip-flop)!':(wMult>1?'Above &pi; — aliases back to '+alias+'&pi;!':'Below &pi; — unique frequency!')}`;
    $('p20DynLook').innerHTML = `<strong>Takeaway:</strong> Discrete frequencies repeat every 2&pi; and fold around &pi;!`;
    drawP20();
  }
  function drawP20() {
    const res = setupCanvas($('canvasP20')); if (!res) return;
    const { ctx, w, h } = res, w0 = parseFloat($('p20W').value) * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 16, 1.25);
    for (let n = 0; n <= 16; n++) drawStem(ctx, xOf(n), midY, yOf(Math.cos(w0 * n)), w0 === Math.PI ? '#894800' : (w0 > Math.PI ? '#b42332' : '#00694e'), 4.5, 2.3);
    const m = (w0/Math.PI).toFixed(2), alias = (2-w0/Math.PI).toFixed(2);
    $('p20Caption').innerHTML = caption([`ω₀ = ${m}π rad/sample`, `ω₀ = ${m}π rad/sample`], w0 === Math.PI ? ['Maximum speed!', 'Maximum Oscillation Speed!'] : (w0 > Math.PI ? [`Alias of ${alias}π`, `Alias of ${alias}π`] : ['Unique Rate ✓', 'Unique Rate ✓']));
  }

  // ==================== TIME SHIFTING x[n - k] ====================
  const baseSig = { 0: 1, 1: 2, 2: 1.5, 3: 0.5 };
  function updateP22() {
    const k = parseInt($('p22K').value, 10);
    const lbl = k === 0 ? 'x[n]' : (k > 0 ? `x[n &minus; ${k}]` : `x[n + ${Math.abs(k)}]`);
    $('p22Badge').textContent = `k = ${k}`;
    $('p22EqMain').innerHTML = `y[n] = <strong style="color:${k>0?'#00694e':(k<0?'#894800':'#155ea5')}">${lbl}</strong>`;
    $('p22EqSub').textContent = k === 0 ? 'Unshifted original sequence (n = 0..3).' : (k > 0 ? `Delayed RIGHT by ${k} samples! Peak moved from n = 1 to n = ${1 + k}.` : `Advanced LEFT by ${Math.abs(k)} samples! Peak moved from n = 1 to n = ${1 + k}.`);
    $('p22DynShift').innerHTML = k === 0 ? `<strong>Unshifted:</strong> Peak of height 2 sits at <strong>n = 1</strong>.` : (k > 0 ? `<strong>DELAYED (+${k}):</strong> Entire shape slides <strong>${k} steps RIGHT</strong>!` : `<strong>ADVANCED (${k}):</strong> Entire shape slides <strong>${Math.abs(k)} steps LEFT</strong>!`);
    $('p22DynCheck').innerHTML = `<strong>Sanity Check:</strong> Plug <em>n = ${1 + k}</em> into ${lbl} &rArr; <em>x[1] = 2</em>!`;
    drawP22();
  }
  function drawP22() {
    const res = setupCanvas($('canvasP22')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt($('p22K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 8, 2.4);
    for (let n = -4; n <= 8; n++) {
      if (baseSig[n]) drawStem(ctx, xOf(n), midY, yOf(baseSig[n]), 'rgba(56,189,248,0.32)', 4, 2);
      const sv = baseSig[n - k] || 0;
      if (sv) drawStem(ctx, xOf(n), midY, yOf(sv), k > 0 ? '#00694e' : (k < 0 ? '#894800' : '#155ea5'), 5.2, 2.8);
    }
    $('p22Caption').innerHTML = caption(['Faded blue = x[n]', 'Faded Blue = Original x[n]'], [`Peak at n = ${1 + k}`, `Shifted Peak at n = ${1 + k}`]);
  }

  // ==================== TIME REVERSAL x[-n] ====================
  let p23Mode = 'orig';
  function setP23Mode(m) {
    p23Mode = m;
    [['p23BtnOrig', 'orig'], ['p23BtnFold', 'fold'], ['p23BtnBoth', 'both']].forEach(([id, mode]) => $(id).setAttribute('aria-pressed', String(m === mode)));
    if (m === 'orig') {
      $('p23EqMain').innerHTML = `${both('', 'x[n]: &nbsp; ')}x[0]=1, x[1]=2, x[2]=1.5, x[3]=0.5`;
      $('p23EqSub').textContent = 'Original causal sequence living on the positive side (n = 0, 1, 2, 3).';
      $('p23DynMode').innerHTML = `<strong>Viewing Original x[n]:</strong> Lives on the right side of the mirror.`;
      $('p23DynMap').innerHTML = `<strong>Click Folded x[&minus;n]</strong> to flip it across n = 0!`;
    } else if (m === 'fold') {
      $('p23EqMain').innerHTML = `x[&minus;n]: &nbsp; y[0]=1, y[&minus;1]=2, y[&minus;2]=1.5, y[&minus;3]=0.5`;
      $('p23EqSub').textContent = 'Every positive index n jumped to −n (perfect mirror image!).';
      $('p23DynMode').innerHTML = `<strong>Viewing Folded x[&minus;n]:</strong> Played backwards across the mirror!`;
      $('p23DynMap').innerHTML = `<strong>Notice:</strong> The stem at <strong>n = 0</strong> didn't move at all!`;
    } else {
      $('p23EqMain').innerHTML = `${both('', 'Overlay: ')}Blue = x[n] &nbsp;|&nbsp; Red = x[&minus;n]`;
      $('p23EqSub').textContent = 'Symmetric mirror reflection across the vertical dashed line at n = 0!';
      $('p23DynMode').innerHTML = `<strong>Overlay View:</strong> Compare both sides of the mirror simultaneously!`;
      $('p23DynMap').innerHTML = `<strong>Mapping:</strong> +1 &harr; &minus;1, +2 &harr; &minus;2, +3 &harr; &minus;3!`;
    }
    drawP23();
  }
  function drawP23() {
    const res = setupCanvas($('canvasP23')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 4, 2.4);
    for (let n = -4; n <= 4; n++) {
      if ((p23Mode === 'orig' || p23Mode === 'both') && baseSig[n]) drawStem(ctx, xOf(n), midY, yOf(baseSig[n]), '#155ea5', 5, 2.6);
      if ((p23Mode === 'fold' || p23Mode === 'both') && baseSig[-n]) drawStem(ctx, xOf(n) + (p23Mode==='both'&&n===0?4:0), midY, yOf(baseSig[-n]), '#b42332', 5, 2.6);
    }
    $('p23Caption').innerHTML = caption(['Mirror: n = 0', 'Mirror Axis: n = 0'], p23Mode === 'orig' ? ['Original x[n]', 'Original x[n]'] : (p23Mode === 'fold' ? ['Reversed x[−n]', 'Reversed x[−n]'] : ['Both Overlaid', 'Both Overlaid']));
  }

  // ==================== SCALING & ADDITION ====================
  const x1Arr = [1, 1, 1, 1, 0, 0, 0, 0], x2Arr = [0, 0.5, 1, 1.5, 1, 0.5, 0, 0];
  function updateP24() {
    const A = parseFloat($('p24A').value), B = parseFloat($('p24B').value);
    const a = A.toFixed(1).replace('-', '−'), b = B.toFixed(1).replace('-', '−');
    $('p24ATxt').textContent = a;
    $('p24BTxt').textContent = b;
    $('p24EqMain').innerHTML = `y[n] = (${a}) x<sub>1</sub>[n] + (${b}) x<sub>2</sub>[n]`;
    const y2 = (A * x1Arr[2] + B * x2Arr[2]).toFixed(2);
    $('p24EqSub').textContent = `Example at n = 2: (${a})(1) + (${b})(1) = ${y2}.`;
    $('p24DynKnobs').innerHTML = `<strong>Mixer Knobs:</strong> Gain A = <strong>${a}</strong>, Gain B = <strong>${b}</strong>.`;
    $('p24DynRes').innerHTML = (A < 0 || B < 0) ? `<strong>Negative Gain!</strong> Flips that track upside-down (phase inversion)!` : `<strong>Sample-by-Sample Sum:</strong> Green stems = scaled blue + scaled yellow at each <em>n</em>!`;
    drawP24();
  }
  function drawP24() {
    const res = setupCanvas($('canvasP24')); if (!res) return;
    const { ctx, w, h } = res, A = parseFloat($('p24A').value), B = parseFloat($('p24B').value);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 7, 3.2);
    const off = Math.max(9, w * 0.015);
    for (let n = 0; n <= 7; n++) {
      drawStem(ctx, xOf(n) - off, midY, yOf(A * x1Arr[n]), '#1a6fe0', 5, 3.4);
      drawStem(ctx, xOf(n) + off, midY, yOf(B * x2Arr[n]), '#dc9a00', 5, 3.4);
      drawStem(ctx, xOf(n), midY, yOf(A * x1Arr[n] + B * x2Arr[n]), '#00694e', 5.2, 2.8);
    }
    $('p24Caption').innerHTML = caption(['Blue = A·x₁, Yellow = B·x₂', 'Blue = A·x₁ | Yellow = B·x₂'], ['Green = y[n]', 'Green = Combined Sum y[n]']);
  }

  // ==================== IMPULSE DECOMPOSITION ====================
  const decSeq = [1.5, 2.5, -1.0, 2.0, 0.5];
  function updateP25() {
    const M = parseInt($('p25M').value, 10);
    $('p25Badge').textContent = `Terms: ${M} / 5`;
    const parts = [];
    for (let k = 0; k < M; k++) {
      const v = decSeq[k], sign = k === 0 ? '' : (v >= 0 ? ' + ' : ' &minus; '), absV = Math.abs(v).toFixed(1);
      const dStr = k === 0 ? '&delta;[n]' : `&delta;[n&minus;${k}]`;
      parts.push(`${sign}${k === 0 && v < 0 ? '&minus;' : ''}${absV}${dStr}`);
    }
    $('p25EqMain').innerHTML = `x<sub>built</sub>[n] = <strong style="color:#894800">${parts.join('')}</strong>`;
    $('p25EqSub').textContent = M === 5 ? '100% REBUILT! Every single sample of x[n] is now represented as a weighted shifted impulse!' : `Added brick #${M} at k = ${M - 1} (height ${decSeq[M - 1]}). Click + to add the next impulse!`;
    $('p25DynTerm').innerHTML = `<strong>Latest Brick (k = ${M - 1}):</strong> <em>(${decSeq[M - 1]}) &middot; &delta;[n ${M - 1 === 0 ? '' : '&minus; ' + (M - 1)}]</em> snapped into place!`;
    $('p25DynWhy').innerHTML = M === 5 ? `<strong>Complete!</strong> Now you see why <em>x[n] = &Sigma; x[k]&delta;[n&minus;k]</em> works for ANY discrete signal!` : `<strong>Progress:</strong> ${M} of 5 Lego impulses added.`;
    drawP25();
  }
  function drawP25() {
    const res = setupCanvas($('canvasP25')); if (!res) return;
    const { ctx, w, h } = res, M = parseInt($('p25M').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -1, 5, 3.0);
    for (let k = 0; k < 5; k++) {
      // Ghost outline of target
      drawStem(ctx, xOf(k), midY, yOf(decSeq[k]), 'rgba(148,163,184,0.22)', 4, 2);
      if (k < M) drawStem(ctx, xOf(k), midY, yOf(decSeq[k]), k === M - 1 ? '#894800' : '#00694e', k === M - 1 ? 6.5 : 5, 3);
    }
    $('p25Caption').innerHTML = caption([`Snapped in: ${M} / 5`, `Impulses Snapped In: ${M} / 5`], M === 5 ? ['Reconstructed ✓', 'Full Signal Reconstructed ✓'] : ['Press + for the next!', 'Press + to snap next impulse!']);
  }

  // ==================== QUIZZES & SCENARIOS ====================
  function checkQuiz(option, qid, ok) {
    const m = {
      c1: ok ? ['Correct! Sampled + Quantized.', 'Correct! Digital = Sampled in time + Quantized in amplitude.'] : [`Page ${topicPosition('dcb60e')}: Digital adds quantization!`, `Remember Page ${topicPosition('dcb60e')}: Discrete-time has exact heights; Digital adds quantization!`],
      c2: ok ? ['Correct! 4 + 1 + 9 = 14.', 'Correct! 4 + 1 + 9 = 14 (squaring makes −1 positive!).'] : ['Square every number before adding!', 'Square every number before adding: 2² + (−1)² + 3²!'],
      c3: ok ? ['Spot on! Decays, flips +/−.', 'Spot on! |−0.5| < 1 decays to 0 while negative sign flips +/−.'] : [`Page ${topicPosition('835898')}: flips sign and shrinks!`, `Check Page ${topicPosition('835898')}: negative base alternates signs, |a| < 1 shrinks!`],
      c4: ok ? ['Correct! ω₀ = π flips every sample!', 'Correct! ω₀ = π flips +1, −1, +1, −1 every single sample!'] : [`Page ${topicPosition('e2b8f6')}: ω₀ = 2π is a flat line!`, `Check Page ${topicPosition('e2b8f6')}: ω₀ = 2π is just a flat line of 1s!`],
    };
    answer(option, qid, ok, m[qid]);
  }
  function checkScen(option, sid, ok) {
    const m = {
      s1: ok ? ['Correct! 100% reproducible, zero drift.', 'Correct! DSP gives 100% reproducibility and zero temperature/aging drift.'] : ['Analog RC parts drift with heat and age!', 'Analog RC components drift with heat and age across units!'],
      s2: ok ? ['Correct! Minus shifts RIGHT (delay).', 'Correct! Minus shifts RIGHT (delay).'] : ['Careful! x[n + 3] advances LEFT!', 'Careful! x[n + 3] advances LEFT; x[n − 3] delays RIGHT!'],
      s3: ok ? ['Correct! u[n] is 0 for n &lt; 0.', 'Correct! u[n] is 0 for n &lt; 0 and 1 for n ≥ 0.'] : ['δ[n] keeps only n = 0!', 'δ[n] would erase everything except n = 0!'],
      s4: ok ? ['Correct! E is infinite, so use P.', 'Correct! Forever periodic waves have infinite E, so we use Average Power P.'] : ['Infinite energy: use Average Power P!', 'A forever wave has infinite total energy—use Average Power P!'],
    };
    answer(option, sid, ok, m[sid]);
  }
  function checkExit(option, eid, ok) {
    const m = {
      e1: ok ? ['Correct! It protects the ADC.', 'Correct! Analog anti-aliasing filter protects the ADC.'] : ['It must sit BEFORE the ADC!', 'Protection must sit physically BEFORE the ADC!'],
      e2: ok ? ['Correct! 3 · δ[0] = 3.', 'Correct! 3 · δ[0] = 3 · 1 = 3.'] : ['At n = 2, δ[0] = 1, times 3!', 'At n = 2, δ[2−2] = δ[0] = 1, multiplied by 3 = 3!'],
      e3: ok ? ['Correct! It unlocks Convolution!', 'Correct! Impulse decomposition directly unlocks Convolution!'] : [`Page ${topicPosition('9817bc')}: that sum IS Convolution!`, `Remember Page ${topicPosition('9817bc')}: summing impulse responses IS Convolution!`],
    };
    answer(option, eid, ok, m[eid]);
  }
  function answer(option, id, ok, words) {
    option.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    option.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = $('fb-' + id); fb.style.color = ok ? '#00694e' : '#b42332';
    fb.innerHTML = both(...words);
  }
  // ==================== REDRAW & MASTER ANIMATION LOOP ====================
  function redrawCurrent(fp) {
    // By fixed slide id, so that slides can be inserted later.
    const map = {
      afc876: drawP2, d80d5f: drawApp1, da59f0: drawApp2, '239b4a': drawApp3, '802e68': drawApp4, '0f298a': drawP8,
      dc4f97: drawP9, dcb60e: drawP10, '1273d5': drawP11, '61eb3a': drawP12, a4543b: drawP13, b3996c: drawP14,
      '2ee7ae': drawP16, '4f5b3d': drawP17, '835898': drawP18, '5b0961': drawP19, e2b8f6: drawP20,
      f5d7cd: drawP22, '3575ae': drawP23, dcde0b: drawP24, '9817bc': drawP25
    };
    const id = typeof fp === 'string' ? fp : currentFp;
    if (map[id]) map[id]();
  }

  let lastTs = 0;
  function animLoop(ts) {
    if (!lastTs) lastTs = ts;
    const dt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    if (currentFp === 'd80d5f' && appState.a1.play) { appState.a1.t += dt * parseFloat(document.getElementById('a1Spd').value); drawApp1(); }
    if (currentFp === 'da59f0' && appState.a2.play) { appState.a2.t += dt * parseFloat(document.getElementById('a2Spd').value); drawApp2(); }
    if (currentFp === '239b4a' && appState.a3.play) { appState.a3.t += dt; drawApp3(); }
    if (currentFp === '802e68' && appState.a4.play) { appState.a4.t += dt; drawApp4(); }
    requestAnimationFrame(animLoop);
  }

  // Initialize all slides
  updateP2(); syncTrBtns('a1'); syncTrBtns('a2'); updateApp1(); updateApp2(); updateApp3(); updateApp4();
  selectPipe(0); updateP8(); updateP9(); setP10Mode('analog'); updateP11(); setP12Case(0);
  updateP13(); setP14Mode('energy'); updateP16(); updateP17(); updateP18(); updateP19();
  updateP20(); updateP22(); setP23Mode('orig'); updateP24(); updateP25();

  requestAnimationFrame(animLoop);

;(() => {
  // ==================== HOUSE FRAME v2 ====================
  const bySlide = new Map(SLIDE_DATA.map((s, i) => [s.slide_fp, { entry: s, article: dspStage.children[i] }]));
  const controls = () => document.getElementById('anim-controls');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const dialog = document.getElementById('detailModal');
  let shown = null, stripOwner = null, restore = null;

  // A slide keeps the rows of its control strip in .deck-strip. The frame has one strip, so the rows move into it.
  function takeStrip(article) {
    const strip = controls(), play = document.getElementById('play'), replay = document.getElementById('reset');
    if (stripOwner) { stripOwner.append(...strip.querySelectorAll('.strip-row')); strip.prepend(play, replay); stripOwner = null; }
    const holder = article.querySelector('.deck-strip');
    strip.classList.toggle('has-rows', !!holder);
    if (!holder) return false;
    strip.append(...holder.children);
    strip.querySelector('[data-row="play"]').prepend(play, replay);
    stripOwner = holder;
    return true;
  }
  // The panel without the strip ends at the foot of the strip, so the strip's height is handed to the layout.
  function joinStrip() {
    const panel = shown && shown.querySelector('.deck-demo');
    if (!panel || !stripOwner) return;
    frame.placeControls(panel, controls());
    panel.parentElement.style.setProperty('--strip-h', `${controls().offsetHeight}px`);
    panel.style.setProperty('--strip-h', `${controls().offsetHeight}px`);
    frame.placeControls(panel, controls());
  }

  // ---------- words beside a demonstration ----------
  // The words grow from 48 px until they fill their panel. All states are measured, so the size does not jump between steps.
  // Order when 48 px does not fit: tighter spacing, then a wider words column.
  function sizeFor(card) {
    card.style.fontSize = '';
    const style = getComputedStyle(card), base = parseFloat(style.fontSize), pad = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
    const height = () => { const parts = [...card.children].filter(e => e.offsetHeight); return parts.reduce((sum, e) => sum + e.offsetHeight, 0) + Math.max(0, parts.length - 1) * parseFloat(getComputedStyle(card).rowGap); };
    const isKey = card.classList.contains('is-key');
    for (let f = isKey ? 1.325 : 1.25; f > 1.001; f -= .025) {
      card.style.fontSize = `${base * f}px`;
      if (height() <= card.clientHeight - pad && (!isKey || card.scrollWidth <= card.clientWidth)) return base * f;
    }
    return base;
  }
  function fitWords(article, demo) {
    const card = article.querySelector('.deck-words.is-fit');
    if (!card) return;
    if (readingNow()) { card.style.fontSize = ''; return; }
    const split = card.parentElement;
    const overflows = () => { const pad = parseFloat(getComputedStyle(card).paddingTop) + parseFloat(getComputedStyle(card).paddingBottom), parts = [...card.children].filter(e => e.offsetHeight);
      return parts.reduce((sum, e) => sum + e.offsetHeight, 0) + Math.max(0, parts.length - 1) * parseFloat(getComputedStyle(card).rowGap) > card.clientHeight - pad + 1; };
    const inEveryState = f => {
      if (!(demo && demo.values)) return [f()];
      const now = demo.get(), out = demo.values.map(v => { demo.set(v); return f(); });
      demo.set(now); return out;
    };
    card.style.fontSize = ''; card.classList.remove('is-tight'); split.classList.remove('is-wide-words');
    if (inEveryState(overflows).some(Boolean)) card.classList.add('is-tight');
    if (inEveryState(overflows).some(Boolean)) split.classList.add('is-wide-words');
    card.style.fontSize = `${Math.min(...inEveryState(() => sizeFor(card)))}px`;
  }

  // ---------- behaviour of each slide, by fixed slide id ----------
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  // values: the states that → walks through; print: the state on paper.
  function stepper({ values, get, set, print, sorted }) {
    const demo = { values, get, set, print };
    demo.enter = (fromEnd, changed) => { if (changed) set(values[fromEnd ? values.length - 1 : 0]); };
    demo.step = dir => {
      const now = get(); let i = values.findIndex(v => same(v, now)), to;
      if (i >= 0) to = values[i + dir];
      else if (sorted) to = dir > 0 ? values.find(v => v > now) : [...values].reverse().find(v => v < now);
      else to = dir > 0 ? values[0] : undefined;
      if (to === undefined) return false;
      set(to); return true;
    };
    demo.showAll = () => set(values[values.length - 1]);
    demo.replay = () => set(values[0]);
    return demo;
  }
  const count = (from, to, by = 1) => Array.from({ length: Math.round((to - from) / by) + 1 }, (_, i) => Math.round((from + i * by) * 100) / 100);
  const slider = (id, values, print) => stepper({ values, print, sorted: values.every((v, i) => !i || v > values[i - 1]),
    get: () => +document.getElementById(id).value,
    set: v => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event('input')); } });
  function animated(demo, key) {
    demo.anim = true;
    const enter = demo.enter, replay = demo.replay;
    demo.enter = (fromEnd, changed) => { if (changed) appState[key].t = 0; enter(fromEnd, changed); };
    demo.replay = () => { appState[key].t = 0; replay(); };
    demo.play = () => { appState[key].play = !appState[key].play; frame.setPlaying(appState[key].play); };
    demo.playing = () => appState[key].play;
    return demo;
  }
  // The slider attribute calls the update function of the slide, so setting a value is all a step has to do.
  const demos = {
    afc876: slider('p2Clean', count(0, 100, 25), 100),
    d80d5f: animated(slider('app1Anc', count(0, 100, 25), 100), 'a1'),
    da59f0: animated(slider('app2Filt', count(0, 100, 25), 100), 'a2'),
    '239b4a': animated(slider('app3Noise', count(0, 50, 10), 50), 'a3'),
    '802e68': animated(slider('app4Range', count(15, 120, 15), 120), 'a4'),
    dbf9a6: stepper({ values: count(0, 4), print: 4, sorted: true, get: () => pipeStage, set: selectPipe }),
    '0f298a': slider('p8Temp', count(25, 85, 15), 85),
    dc4f97: slider('p9N', count(0, 10), 10),
    dcb60e: stepper({ values: [['analog', 2], ['discrete', 2], ['digital', 2], ['digital', 3], ['digital', 4]], print: ['digital', 4],
      get: () => [p10Mode, p10Mode === 'digital' ? +document.getElementById('p10Bits').value : 2],
      set: ([mode, bits]) => { document.getElementById('p10Bits').value = bits; setP10Mode(mode); } }),
    '1273d5': slider('p11Noise', count(0, 100, 25), 50),
    '61eb3a': stepper({ values: [0, 1, 2], print: 2, sorted: true, get: () => p12Case, set: setP12Case }),
    a4543b: slider('p13N', count(1, 6), 6),
    b3996c: stepper({ values: ['energy', 'power'], print: 'power', get: () => p14Mode, set: setP14Mode }),
    '2ee7ae': slider('p16K', count(-4, 4), 2),
    '4f5b3d': slider('p17K', count(-3, 4), 0),
    '835898': slider('p18A', [0.8, 1.2, -0.8, -1.2], 0.8),
    '5b0961': slider('p19N', count(0, 8), 1),
    e2b8f6: slider('p20W', count(0, 1.75, .25), 1),
    f5d7cd: slider('p22K', count(-3, 4), 2),
    '3575ae': stepper({ values: ['orig', 'fold', 'both'], print: 'both', get: () => p23Mode, set: setP23Mode }),
    dcde0b: stepper({ values: [[1, .5], [1.5, .5], [-1, .5]], print: [1, .5],
      get: () => ['p24A', 'p24B'].map(id => +document.getElementById(id).value),
      set: ([a, b]) => { document.getElementById('p24A').value = a; document.getElementById('p24B').value = b; updateP24(); } }),
    '9817bc': slider('p25M', count(1, 5), 5),
  };
  if (reduced.matches) Object.values(appState).forEach(s => { s.play = false; });
  let demo = null;

  const list = SLIDE_DATA.map((s, i) => {
    const page = dspStage.children[i];
    return { label: page.dataset.title || s.focus, section: page.dataset.section, fp: s.slide_fp };
  });
  // Slides with parts that appear one by one (road map cards, myth rows): the same keys as in the kit.
  const parts = () => shown ? [...shown.querySelectorAll('.anim-step')] : [];
  const lastStep = () => Math.max(0, ...parts().map(p => +p.dataset.step || 1));
  let at = 0;
  const showStep = n => { at = n; parts().forEach(p => p.classList.toggle('revealed', (+p.dataset.step || 1) <= n)); };

  function layout() { if (!shown) return; fitWords(shown, demo); joinStrip(); redrawCurrent(); }

  frame = HouseFrame.mount({
    stage: dspStage,
    headerSvg: document.getElementById('house-header-svg').innerHTML,
    footerSvg: document.getElementById('house-footer-svg').innerHTML,
    slides: list,
    onSlide(i, fromEnd) {
      const { entry, article } = bySlide.get(list[i].fp), changed = article !== shown;
      if (changed && dialog.open) dialog.close();
      shown = article;
      [...dspStage.querySelectorAll(':scope > .child-slide')].forEach(a => a.classList.toggle('active', a === article));
      document.getElementById('slide-number').textContent = String(i + 1); // plain integer: 1, 2, 3
      currentFp = entry.slide_fp;
      document.title = `${DECK_TITLE} — ${i + 1}`;
      demo = demos[currentFp] || null;
      const hasStrip = takeStrip(article);
      frame.setControls(hasStrip ? article.querySelector('.deck-demo') : null, { pause: !!(demo && demo.anim), replay: !!demo });
      if (demo) { demo.enter(fromEnd, changed); if (demo.anim) frame.setPlaying(demo.playing()); joinStrip(); }
      showStep(fromEnd || frame.reading() ? lastStep() : Math.min(1, lastStep()));
      fitWords(article, demo);
      joinStrip();
      setTimeout(redrawCurrent, 25);
    },
    onStep(dir) {
      if (dialog.open) return true;
      if (demo) return demo.step(dir);
      const to = at + dir;
      if (to < 1 || to > lastStep()) return false;
      showStep(to); return true;
    },
    onShowAll() { if (demo) demo.showAll(); else showStep(lastStep()); },
    onReplay() { if (demo) demo.replay(); else showStep(Math.min(1, lastStep())); },
    onPlay() { if (demo && demo.anim) demo.play(); },
  });
  [...document.querySelectorAll('.house-toc a span')].forEach((n, i) => { n.textContent = String(i + 1); });
  addEventListener('resize', () => { if (!restore) layout(); });
  document.fonts.ready.then(layout);

  // ==================== WHOLE-DECK PRINT ====================
  // One 16:9 page per slide in the stage layout: every slide is laid out, shown in its last state and drawn, then put back.
  function beforePrint() {
    if (restore) return;
    const root = document.documentElement, undo = [];
    root.classList.add('is-printing');
    const pages = [...dspStage.querySelectorAll(':scope > .child-slide')];
    pages.forEach((page, i) => {
      const frameBox = document.createElement('div');
      frameBox.className = 'print-art'; frameBox.setAttribute('aria-hidden', 'true');
      frameBox.innerHTML = ['house-header-svg', 'house-footer-svg'].map(id => document.getElementById(id).innerHTML).join('')
        .replace(/id="([^"]+)"/g, `id="p${i}-$1"`).replace(/url\(#([^)]+)\)/g, `url(#p${i}-$1)`);
      const number = document.createElement('span');
      number.className = 'print-number'; number.textContent = i + 1;
      page.append(frameBox, number);
      undo.push(() => { frameBox.remove(); number.remove(); });
    });
    const hidden = [...dspStage.querySelectorAll('.anim-step:not(.revealed)')];
    hidden.forEach(p => p.classList.add('revealed'));
    undo.push(() => hidden.forEach(p => p.classList.remove('revealed')));
    // Quizzes are printed unanswered.
    dspStage.querySelectorAll('.quiz-card').forEach(card => { const was = card.innerHTML;
      card.querySelector('.quiz-feedback').innerHTML = '';
      card.querySelectorAll('.quiz-option').forEach(o => o.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
      undo.push(() => { card.innerHTML = was; }); });
    Object.values(demos).forEach(d => { const was = d.get(); d.set(d.print); undo.push(() => d.set(was)); });
    pages.forEach(page => fitWords(page, null));
    SLIDE_DATA.forEach(s => redrawCurrent(s.slide_fp));
    restore = () => { root.classList.remove('is-printing'); undo.reverse().forEach(f => f()); };
  }
  function afterPrint() { if (restore) { restore(); restore = null; layout(); } }
  addEventListener('beforeprint', beforePrint);
  addEventListener('afterprint', afterPrint);

  // P pauses (Space and R belong to the frame). Enter or Space choose a quiz option or a pipeline block.
  // While the dialog is open no key moves the deck.
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    if (dialog.open) { if (e.key !== 'Escape') e.stopPropagation(); return; }
    const target = e.target instanceof Element ? e.target : null;
    if (target && target.matches('.quiz-option, .pipe-block') && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); e.stopPropagation(); target.click(); return; }
    const onRange = target && target.matches('input[type="range"]');
    if (demo && demo.anim && (e.key.toLowerCase() === 'p' || (e.key === ' ' && onRange))) { e.preventDefault(); e.stopPropagation(); demo.play(); }
  }, true);
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => { if (modalOpener && modalOpener.isConnected) modalOpener.focus(); });
})();
