const dspStage=document.getElementById('stage');
dspStage.classList.add('dsp_lesson');
dspStage.innerHTML='<div class="dsp_lesson__topics">'+SLIDE_HTML.join('')+'</div>';

  // ==================== NAVIGATION & JUMP MENU ====================
  const slides = document.querySelectorAll('.dsp_lesson__topic');
  const totalSlides = slides.length;
  const topicPosition = key => Array.from(slides).findIndex(slide => slide.dataset.topic === key) + 1;
  document.querySelectorAll('[data-reference]').forEach(ref => {
    ref.textContent = topicPosition(ref.dataset.reference);
  });
  let currentSlide = 0;

  const slideTitles = [
    "Welcome & 5-Part Roadmap",
    "Why Learn DSP? (Real-World Uses)",
    "App 1: Audio Noise Cancellation",
    "App 2: Medical ECG Hum Filtering",
    "App 3: Telecommunications (0s & 1s)",
    "App 4: Radar Echo Detection",
    "The 5-Stage DSP Pipeline",
    "Digital vs. Analog Comparator Lab",
    "Symbol Decoder: x(t) vs. x[n]",
    "3 Types: Analog, Discrete, Digital",
    "Deterministic vs. Random Signals",
    "Periodic vs. Aperiodic Sequences",
    "Symbol Decoder: Signal Energy E",
    "Energy Signal vs. Power Signal",
    "Parts 1–2 Checkpoint",
    "Building Block 1: Unit Impulse δ[n]",
    "Building Block 2: Unit Step u[n]",
    "Building Block 3: Real Exponentials",
    "Gentle Bridge: Complex Exponentials",
    "Building Block 4: Discrete Sinusoids",
    "Part 3 Checkpoint",
    "Operation 1: Time Shifting x[n−k]",
    "Operation 2: Time Reversal x[−n]",
    "Operations 3–4: Scaling & Addition",
    "Impulse Decomposition (x[k]δ[n−k])",
    "Engineering Decision Lab",
    "5 Beginner Myths — Busted!",
    "Exam-Ready Master Cheat Sheet",
    "3-Prompt Rapid Exit Ticket",
    "Final 6-Question Mastery Quiz"
  ];

  const jumpSel = document.getElementById('jumpSel');
  slideTitles.forEach((t, i) => { const o = document.createElement('option'); o.value = i; o.textContent = t; jumpSel.appendChild(o); });

  function goToSlide(idx) { if(idx>=0 && idx<totalSlides) window.SeamlessDeck.go(idx+1); }
  function activateSource(idx) {
    if (idx < 0 || idx >= totalSlides) return;
    slides[currentSlide].classList.remove('dsp_lesson__topic--active');
    currentSlide = idx;
    slides[currentSlide].classList.add('dsp_lesson__topic--active');
    document.getElementById('slideCounter').textContent = `${currentSlide + 1} / ${totalSlides}`;
    document.getElementById('progressFill').style.width = `${((currentSlide + 1) / totalSlides) * 100}%`;
    jumpSel.value = currentSlide;
    setTimeout(redrawCurrent, 25);
  }
  function nextSlide() { goToSlide(currentSlide + 1); }
  function prevSlide() { goToSlide(currentSlide - 1); }
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeModal();


  });

  function changeVal(id, delta, cb) {
    const el = document.getElementById(id);
    const mn = parseFloat(el.min), mx = parseFloat(el.max), cur = parseFloat(el.value);
    const nxt = Math.round(Math.max(mn, Math.min(mx, cur + delta)) * 100) / 100;
    if (nxt !== cur) { el.value = nxt; cb(); }
  }
  function setupCanvas(canvas) {
    if (!canvas) return null;
    const dpr = window.devicePixelRatio || 1, rect = canvas.getBoundingClientRect();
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
    document.getElementById('mTag').textContent = d.tag;
    document.getElementById('mTitle').textContent = d.title;
    document.getElementById('mWant').innerHTML = d.want;
    document.getElementById('mAvoid').innerHTML = d.avoid;
    document.getElementById('mGoal').innerHTML = d.goal;
    document.getElementById('detailModal').classList.add('engineering_brief__dialog--open');
  }
  function closeModal() { document.getElementById('detailModal').classList.remove('engineering_brief__dialog--open'); }

  // ==================== HELPER: STEM PLOT ====================
  function drawStemAxes(ctx, w, h, nMin, nMax, yMax) {
    const padL = 34, padR = 20, padT = 22, padB = 26, pw = w - padL - padR, ph = h - padT - padB;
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
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace';
    for (let n = nMin; n <= nMax; n++) {
      if (nMax - nMin > 16 && n % 2 !== 0) continue;
      ctx.fillText(n, xOf(n) - (n < 0 ? 7 : 3), h - 8);
    }
    return { xOf, yOf, midY, padL, padT };
  }
  function drawStem(ctx, x, midY, y, col, r = 4.5, lw = 2.4) {
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(x, midY); ctx.lineTo(x, y); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  }

  // ==================== WHY LEARN DSP DEMO ====================
  function updateP2() {
    const c = parseInt(document.getElementById('p2Clean').value, 10);
    document.getElementById('p2Badge').textContent = `DSP: ${c}%`;
    document.getElementById('p2EqMain').innerHTML = `y[n] = Signal[n] + <strong style="color:${c===100?'#00694e':'#b42332'}">${((100 - c) / 100).toFixed(2)}</strong> &middot; Noise[n]`;
    document.getElementById('p2EqSub').textContent = c === 0 ? 'Raw digitized recording: heavy static hides the clean wave.' : (c === 100 ? 'Full DSP cleanup: pure signal recovered cleanly in software!' : `DSP removed ${c}% of the unwanted interference.`);
    document.getElementById('p2DynEffect').innerHTML = c === 100 ? `<strong>Right now (100% DSP):</strong> <span class="dsp_lesson__result">Crystal clear!</span> Same hardware—just software math!` : `<strong>Right now (${c}% DSP):</strong> Drag the slider to <strong>100%</strong> to watch software erase the noise!`;
    drawP2();
  }
  function drawP2() {
    const res = setupCanvas(document.getElementById('canvasP2')); if (!res) return;
    const { ctx, w, h } = res, c = parseInt(document.getElementById('p2Clean').value, 10), rem = (100 - c) / 100;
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
    document.getElementById('p2Caption').innerHTML = `<span>Noise Remaining: ${100 - c}%</span><span>${c === 100 ? 'Pure Signal Recovered ✓' : 'Noisy Digitized Signal'}</span>`;
  }

  // ==================== ANIMATED REAL-WORLD APPS () ====================
  const appState = {
    a1: { play: true, t: 0, tr: [true, true, true], ov: false },
    a2: { play: true, t: 0, tr: [true, true, true], ov: false },
    a3: { play: true, t: 0 },
    a4: { play: true, t: 0 }
  };
  function togglePlay(k) {
    appState[k].play = !appState[k].play;
    const idMap = { a1: 'app1PlayBtn', a2: 'app2PlayBtn', a3: 'app3PlayBtn', a4: 'app4PlayBtn' };
    document.getElementById(idMap[k]).textContent = appState[k].play ? 'Pause' : 'Play';
  }
  function syncTrBtns(k) {
    const s = appState[k], cls = k === 'a1' ? ['signal_tracks__toggle--interference','signal_tracks__toggle--selected','signal_tracks__toggle--input'] : ['signal_tracks__toggle--input','signal_tracks__toggle--interference','signal_tracks__toggle--selected'];
    for (let i = 0; i < 3; i++) document.getElementById(`${k}T${i}`).className = (!s.ov && s.tr[i]) ? ('signal_tracks__toggle ' + cls[i]) : 'signal_tracks__toggle';
    document.getElementById(`${k}Ov`).className = s.ov ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
  }
  function toggleTr(k, i) {
    const s = appState[k];
    if (s.ov) { s.ov = false; s.tr = [false, false, false]; s.tr[i] = true; }
    else { s.tr[i] = !s.tr[i]; if (!s.tr.some(Boolean)) s.tr[i] = true; }
    syncTrBtns(k); if (k === 'a1') drawApp1(); else drawApp2();
  }
  function toggleOv(k) { appState[k].ov = !appState[k].ov; syncTrBtns(k); if (k === 'a1') drawApp1(); else drawApp2(); }

  // Audio ANC
  function updateApp1() {
    const p = parseInt(document.getElementById('app1Anc').value, 10), g = p / 100;
    document.getElementById('app1Badge').textContent = `ANC: ${p}%`;
    document.getElementById('app1EqMain').innerHTML = `Ear[n] = Noise[n] + (&minus;${g.toFixed(2)} &middot; Noise[n]) = <strong style="color:${p===100?'#00694e':'#894800'}">${(1-g).toFixed(2)} &middot; Noise[n]</strong>`;
    document.getElementById('app1EqSub').textContent = p === 100 ? 'Exact destructive interference — cabin roar drops to flat silence!' : `Anti-noise cancels ${p}% of the engine wave.`;
    document.getElementById('app1DynMix').innerHTML = `<strong>Anti-Noise Gain (${p}%):</strong> Generating inverted wave at <strong>&minus;${p}%</strong> strength.`;
    document.getElementById('app1DynRes').innerHTML = p === 100 ? `<strong>Result:</strong> <span class="dsp_lesson__result">FLAT ZERO!</span> Complete noise cancellation!` : `<strong>Result:</strong> ${100 - p}% of the roar still reaches your ear.`;
    drawApp1();
  }
  function drawApp1() {
    const res = setupCanvas(document.getElementById('canvasApp1')); if (!res) return;
    const { ctx, w, h } = res, g = parseInt(document.getElementById('app1Anc').value, 10) / 100, s = appState.a1;
    ctx.clearRect(0, 0, w, h);
    const padX = 14, pw = w - 28, padT = 8, padB = 10, gap = 6;
    const noiseFn = r => Math.sin(r * Math.PI * 6 - s.t * 4) * 0.7 + Math.sin(r * Math.PI * 10 - s.t * 6) * 0.3;
    function box(y0, bh, title, col) {
      const mid = y0 + bh * 0.56;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#e5effa'; ctx.fillRect(padX, y0, pw, bh); ctx.strokeRect(padX, y0, pw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.beginPath(); ctx.moveTo(padX, mid); ctx.lineTo(padX + pw, mid); ctx.stroke();
      ctx.fillStyle = col; ctx.font = 'bold 10px sans-serif'; ctx.fillText(title, padX + 8, y0 + 13);
      return { mid, amp: bh * 0.34 };
    }
    if (s.ov) {
      const b = box(padT, h - padT - padB, 'OVERLAY (1 + 2): Red = Cabin Noise | Blue = Inverted Anti-Noise', '#155ea5');
      [ { col:'#b42332', mul:1 }, { col:'#155ea5', mul:-g } ].forEach(wObj => {
        ctx.strokeStyle = wObj.col; ctx.lineWidth = 2.2; ctx.beginPath();
        for (let i = 0; i <= 180; i++) { const r = i/180, x = padX+6+r*(pw-12), y = b.mid - noiseFn(r)*wObj.mul*b.amp; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }
        ctx.stroke();
      });
    } else {
      const act = [0, 1, 2].filter(i => s.tr[i]), bh = (h - padT - padB - gap * (act.length - 1)) / act.length;
      act.forEach((tr, idx) => {
        const y0 = padT + idx * (bh + gap);
        const cfg = [
          { t: '1. Unwanted Airplane Engine Noise', c: '#b42332', m: 1 },
          { t: `2. DSP Anti-Noise (−${Math.round(g*100)}% Inverted)`, c: '#155ea5', m: -g },
          { t: `3. What Your Ear Hears (${Math.round((1-g)*100)}% Remaining)`, c: '#00694e', m: 1 - g }
        ][tr];
        const b = box(y0, bh, cfg.t, cfg.c);
        ctx.strokeStyle = cfg.c; ctx.lineWidth = 2.2; ctx.beginPath();
        for (let i = 0; i <= 180; i++) { const r = i/180, x = padX+6+r*(pw-12), y = b.mid - noiseFn(r)*cfg.m*b.amp; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }
        ctx.stroke();
      });
    }
    document.getElementById('app1Caption').innerHTML = `<span>ANC Strength: ${Math.round(g*100)}%</span><span>${g===1?'Silence Achieved ✓':'Remaining Noise: ' + Math.round((1-g)*100) + '%'}</span>`;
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
    const f = parseInt(document.getElementById('app2Filt').value, 10);
    document.getElementById('app2Badge').textContent = `Filter: ${f}%`;
    document.getElementById('app2EqMain').innerHTML = `ECG<sub>out</sub>[n] = Heart[n] + <strong style="color:${f===100?'#00694e':'#b42332'}">${((100-f)/100).toFixed(2)}</strong> &middot; Hum<sub>50Hz</sub>[n]`;
    document.getElementById('app2EqSub').textContent = f === 100 ? '50/60 Hz wall-outlet hum completely stripped—QRS heartbeat spikes are razor sharp!' : 'Power-line static makes it hard for doctors to read the heartbeat.';
    document.getElementById('app2DynFilt').innerHTML = `<strong>Digital Notch Filter (${f}%):</strong> Removing ${f}% of the 50/60 Hz power hum.`;
    document.getElementById('app2DynRes').innerHTML = f === 100 ? `<strong>Doctor's Screen:</strong> <span class="dsp_lesson__result">Clean clinical ECG!</span>` : `<strong>Doctor's Screen:</strong> Still fuzzy—push filter to 100%!`;
    drawApp2();
  }
  function drawApp2() {
    const res = setupCanvas(document.getElementById('canvasApp2')); if (!res) return;
    const { ctx, w, h } = res, rem = (100 - parseInt(document.getElementById('app2Filt').value, 10)) / 100, s = appState.a2;
    ctx.clearRect(0, 0, w, h);
    const padX = 14, pw = w - 28, padT = 8, padB = 10, gap = 6;
    const hum = r => 0.48 * Math.sin(r * Math.PI * 56 - s.t * 16);
    function box(y0, bh, title, col) {
      const mid = y0 + bh * 0.66;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#e5effa'; ctx.fillRect(padX, y0, pw, bh); ctx.strokeRect(padX, y0, pw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.beginPath(); ctx.moveTo(padX, mid); ctx.lineTo(padX + pw, mid); ctx.stroke();
      ctx.fillStyle = col; ctx.font = 'bold 10px sans-serif'; ctx.fillText(title, padX + 8, y0 + 13);
      return { mid, amp: bh * 0.45 };
    }
    if (s.ov) {
      const b = box(padT, h - padT - padB, 'OVERLAY (1 + 3): Green = True Heartbeat | Blue = DSP Output', '#155ea5');
      [ { c:'rgba(52,211,153,0.7)', rMul:0 }, { c:'#155ea5', rMul:rem } ].forEach(o => {
        ctx.strokeStyle = o.c; ctx.lineWidth = 2; ctx.beginPath();
        for (let i = 0; i <= 260; i++) { const r = i/260, x = padX+6+r*(pw-12), v = ecgWave(r*2.4 - s.t*0.35) + o.rMul*hum(r); i===0?ctx.moveTo(x,b.mid-v*b.amp):ctx.lineTo(x,b.mid-v*b.amp); }
        ctx.stroke();
      });
    } else {
      const act = [0, 1, 2].filter(i => s.tr[i]), bh = (h - padT - padB - gap * (act.length - 1)) / act.length;
      act.forEach((tr, idx) => {
        const y0 = padT + idx * (bh + gap);
        const cfg = [
          { t: '1. True Heartbeat (ECG)', c: '#00694e', m: 0 },
          { t: '2. Raw Skin Electrode (Buried in 50/60 Hz Hum)', c: '#b42332', m: 1 },
          { t: `3. DSP Notch Filter Output (${Math.round((1-rem)*100)}% Cleaned)`, c: '#155ea5', m: rem }
        ][tr];
        const b = box(y0, bh, cfg.t, cfg.c);
        ctx.strokeStyle = cfg.c; ctx.lineWidth = tr === 1 ? 1.5 : 2.1; ctx.beginPath();
        for (let i = 0; i <= 260; i++) { const r = i/260, x = padX+6+r*(pw-12), v = ecgWave(r*2.4 - s.t*0.35) + cfg.m*hum(r); i===0?ctx.moveTo(x,b.mid-v*b.amp):ctx.lineTo(x,b.mid-v*b.amp); }
        ctx.stroke();
      });
    }
    document.getElementById('app2Caption').innerHTML = `<span>50/60 Hz Hum Removed: ${Math.round((1-rem)*100)}%</span><span>${rem===0?'Razor-Sharp QRS Heartbeat ✓':'Power-Line Static Present'}</span>`;
  }

  // Telecom
  const telecomBits = [1, 0, 1, 1, 0, 1, 0, 0];
  function updateApp3() {
    const n = parseInt(document.getElementById('app3Noise').value, 10);
    document.getElementById('app3Badge').textContent = `Noise: ${n}%`;
    const ok = n < 45;
    document.getElementById('app3EqMain').innerHTML = ok
      ? `Recovered Bits = <strong style="color:#00694e">[ 1, 0, 1, 1, 0, 1, 0, 0 ] &mdash; 100% SPOTLESS!</strong>`
      : `Heavy Noise (${n}%): <strong style="color:#894800">Approaching Threshold Limit (Need Error-Correction!)</strong>`;
    document.getElementById('app3EqSub').textContent = `Decision Rule: Sample > 0.5 → Bit 1 | Sample ≤ 0.5 → Bit 0.`;
    document.getElementById('app3DynNoise').innerHTML = `<strong>Channel Interference (${n}%):</strong> Noise shakes the analog waveform permanently.`;
    document.getElementById('app3DynRes').innerHTML = ok ? `<strong>Digital Advantage:</strong> Threshold detector erases 100% of the noise and rebuilds perfect 0s &amp; 1s!` : `<strong>Limit Reached:</strong> When noise exceeds 50%, bits can flip—so 5G adds error-correcting codes!`;
    drawApp3();
  }
  function drawApp3() {
    const res = setupCanvas(document.getElementById('canvasApp3')); if (!res) return;
    const { ctx, w, h } = res, nAmt = parseInt(document.getElementById('app3Noise').value, 10) / 100, t = appState.a3.t;
    ctx.clearRect(0, 0, w, h);
    const padX = 18, pw = w - 36, h1 = h * 0.44, yTop = 10, yBot = h * 0.54;
    // Top: Noisy Received Signal + 0.5 Threshold
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#b6cbe1';
    ctx.fillRect(padX, yTop, pw, h1); ctx.strokeRect(padX, yTop, pw, h1);
    ctx.fillStyle = '#b42332'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('1. Noisy Wireless Signal Arriving at Phone (Yellow Dashed = 0.5 Threshold)', padX + 8, yTop + 14);
    const base1 = yTop + h1 - 14, hi1 = yTop + 26, thY = (base1 + hi1) / 2;
    ctx.strokeStyle = '#894800'; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(padX, thY); ctx.lineTo(padX + pw, thY); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, bIdx = Math.min(7, Math.floor(r * 8)), bit = telecomBits[bIdx];
      const noi = Math.sin(i * 1.7 + t * 14) * Math.cos(i * 0.9 - t * 9) * nAmt * 0.95;
      const val = Math.max(-0.2, Math.min(1.2, bit + noi));
      const x = padX + 6 + r * (pw - 12), y = base1 - val * (base1 - hi1);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Bottom: Clean Regenerated Digital Bits
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#00694e';
    ctx.fillRect(padX, yBot, pw, h1); ctx.strokeRect(padX, yBot, pw, h1);
    ctx.fillStyle = '#00694e'; ctx.fillText('2. Digital DSP Regenerated Bits (Noise Completely Erased!)', padX + 8, yBot + 14);
    const base2 = yBot + h1 - 14, hi2 = yBot + 26;
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const x1 = padX + 6 + (i / 8) * (pw - 12), x2 = padX + 6 + ((i + 1) / 8) * (pw - 12), y = telecomBits[i] ? hi2 : base2;
      if (i === 0) ctx.moveTo(x1, y); else ctx.lineTo(x1, y);
      ctx.lineTo(x2, y);
      ctx.fillStyle = '#243f5d'; ctx.font = 'bold 11px monospace'; ctx.fillText(telecomBits[i], (x1 + x2) / 2 - 4, yBot + h1 - 2);
    }
    ctx.stroke();
    document.getElementById('app3Caption').innerHTML = `<span>Channel Noise: ${Math.round(nAmt*100)}%</span><span>Digital Output: 8/8 Bits Cleanly Recovered ✓</span>`;
  }

  // Radar
  function updateApp4() {
    const d = parseInt(document.getElementById('app4Range').value, 10);
    const tMs = ((2 * d) / 300).toFixed(2);
    document.getElementById('app4Badge').textContent = `Range: ${d} km`;
    document.getElementById('app4EqMain').innerHTML = `Echo Delay t = <span class="equation__fraction"><span class="equation__numerator">2 &times; ${d} km</span><span class="equation__denominator">300 km/ms</span></span> = <strong style="color:#00694e">${tMs} ms</strong>`;
    document.getElementById('app4EqSub').textContent = `DSP matched filter turns the invisible echo at ${tMs} ms into a sharp detection spike!`;
    document.getElementById('app4DynDist').innerHTML = `<strong>Target Distance (${d} km):</strong> Radio echo returns after <strong>${tMs} ms</strong>.`;
    document.getElementById('app4DynRes').innerHTML = `<strong>DSP Win:</strong> Even though Track 1 looks like pure static, Track 2 pinpoints <strong>${d} km</strong> accurately!`;
    drawApp4();
  }
  function drawApp4() {
    const res = setupCanvas(document.getElementById('canvasApp4')); if (!res) return;
    const { ctx, w, h } = res, d = parseInt(document.getElementById('app4Range').value, 10), t = appState.a4.t;
    ctx.clearRect(0, 0, w, h);
    const padX = 16, pw = w - 32, h1 = h * 0.43, y1 = 10, y2 = h * 0.53, posR = d / 135;
    // Top: Raw Noisy Antenna Return
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#b6cbe1'; ctx.fillRect(padX, y1, pw, h1); ctx.strokeRect(padX, y1, pw, h1);
    ctx.fillStyle = '#b42332'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('1. Raw Radar Antenna Signal (Weak Echo Completely Buried in Static!)', padX + 8, y1 + 14);
    const m1 = y1 + h1 * 0.58;
    ctx.strokeStyle = '#415975'; ctx.lineWidth = 1.4; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, echo = 0.28 * Math.exp(-Math.pow((r - posR) / 0.025, 2));
      const stat = 0.52 * Math.sin(i * 2.3 + t * 18) * Math.cos(i * 1.4 - t * 11);
      const x = padX + 6 + r * (pw - 12), y = m1 - (echo + stat) * (h1 * 0.48);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Bottom: DSP Matched Filter Output
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#00694e'; ctx.fillRect(padX, y2, pw, h1); ctx.strokeRect(padX, y2, pw, h1);
    ctx.fillStyle = '#00694e'; ctx.fillText(`2. DSP Matched-Filter Output → Sharp Target Lock at ${d} km!`, padX + 8, y2 + 14);
    const b2 = y2 + h1 - 12;
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.4; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const r = i / 200, peak = Math.exp(-Math.pow((r - posR) / 0.018, 2));
      const ripple = 0.08 * Math.abs(Math.sin(i * 1.9 + t * 8));
      const x = padX + 6 + r * (pw - 12), y = b2 - (peak * 0.85 + ripple) * (h1 - 30);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    const tx = padX + 6 + posR * (pw - 12);
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(tx, b2 - 0.85 * (h1 - 30), 5, 0, Math.PI * 2); ctx.fill();
    document.getElementById('app4Caption').innerHTML = `<span>Target Range: ${d} km</span><span>Echo Delay: ${((2*d)/300).toFixed(2)} ms — Locked ✓</span>`;
  }

  // ==================== 5-STAGE DSP PIPELINE ====================
  const pipeInfo = [
    { p: '<strong>Stage 1 — Anti-Aliasing Filter (Analog Lowpass):</strong> Removes ultra-fast interference frequencies BEFORE sampling so they cannot disguise themselves as fake slow waves.', d: 'Because aliasing happens irreversibly inside the ADC, this analog "bouncer at the door" MUST sit physically in front of the ADC chip.', ex: '<strong>Example:</strong> Blocks ultrasonic >20 kHz hiss before a 44.1 kHz audio ADC.' },
    { p: '<strong>Stage 2 — Analog-to-Digital Converter (ADC):</strong> Converts the continuous voltage into a discrete list of rounded binary numbers <em>x[n]</em>.', d: 'Performs two jobs: <strong>Sampling</strong> (taking snapshots every T_s seconds) and <strong>Quantization</strong> (rounding each height to finite digital bit levels).', ex: '<strong>Example:</strong> A 16-bit audio ADC snaps 44,100 times/sec and maps voltage to 65,536 levels.' },
    { p: '<strong>Stage 3 — Digital Signal Processor (DSP):</strong> Runs software math on the numbers <em>x[n]</em> to produce clean/enhanced numbers <em>y[n]</em>.', d: 'Can be a microcontroller, smartphone CPU, FPGA, or Python script. Because it is pure math, you can change the filter just by updating code!', ex: '<strong>Example:</strong> Active noise cancellation, ECG 50/60 Hz notch filter, MP3 compression.' },
    { p: '<strong>Stage 4 — Digital-to-Analog Converter (DAC):</strong> Turns processed numbers <em>y[n]</em> back into a continuous-time staircase electrical voltage.', d: 'Each number in memory is held as a flat voltage step for one clock tick T_s, creating a blocky staircase approximation of the wave.', ex: '<strong>Example:</strong> Your phone\'s headphone DAC converting Spotify numbers into speaker voltage.' },
    { p: '<strong>Stage 5 — Reconstruction (Smoothing) Filter:</strong> An analog lowpass filter that polishes the sharp corners off the DAC staircase.', d: 'Removes the artificial high-frequency stair-step edges so the final analog wave sent to your speaker or actuator is silky smooth.', ex: '<strong>Example:</strong> Ensures crisp, natural-sounding audio instead of harsh digital buzz.' }
  ];
  function selectPipe(i) {
    for (let k = 0; k < 5; k++) document.getElementById('pipe' + k).classList.toggle('signal_chain__stage--selected', k === i);
    document.getElementById('pipePurpose').innerHTML = pipeInfo[i].p;
    document.getElementById('pipeDetail').innerHTML = pipeInfo[i].d;
    document.getElementById('pipeExample').innerHTML = pipeInfo[i].ex;
  }

  // ==================== DIGITAL VS ANALOG DRIFT ====================
  function updateP8() {
    const temp = parseInt(document.getElementById('p8Temp').value, 10);
    const driftPct = ((temp - 25) / 60) * 18;
    const analogFc = Math.round(500 * (1 - driftPct / 100));
    document.getElementById('p8Badge').innerHTML = `Temp: ${temp}&deg;C`;
    document.getElementById('p8EqMain').innerHTML = `Analog Cutoff: <strong style="color:${temp>25?'#b42332':'#155ea5'}">${analogFc} Hz</strong> &nbsp;|&nbsp; Digital Cutoff: <strong style="color:#00694e">500.00 Hz (Exact!)</strong>`;
    document.getElementById('p8EqSub').textContent = `At ${temp}°C, analog resistor/capacitor tolerances shift cutoff by −${driftPct.toFixed(1)}%, while digital math stays locked at 500 Hz!`;
    document.getElementById('p8DynDrift').innerHTML = temp === 25 ? `<strong>Fresh at 25&deg;C:</strong> Both start at 500 Hz—now heat up the room!` : `<strong>At ${temp}&deg;C:</strong> Analog drifted to <span class="dsp_lesson__warning_term">${analogFc} Hz</span>; Digital is still <span class="dsp_lesson__result">500.00 Hz</span>!`;
    drawP8();
  }
  function drawP8() {
    const res = setupCanvas(document.getElementById('canvasP8')); if (!res) return;
    const { ctx, w, h } = res, temp = parseInt(document.getElementById('p8Temp').value, 10);
    const analogFc = 500 * (1 - ((temp - 25) / 60) * 0.18);
    ctx.clearRect(0, 0, w, h);
    const gx = 34, gw = w - 58, gt = 26, gb = h - 26, gh = gb - gt;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gx, gt); ctx.lineTo(gx, gb); ctx.lineTo(gx + gw, gb); ctx.stroke();
    // Digital filter curve (rock solid at 500 Hz)
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.8; ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const f = (i / 160) * 1000, mag = 1 / Math.sqrt(1 + Math.pow(f / 500, 10));
      const x = gx + (f / 1000) * gw, y = gb - mag * gh;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Analog filter curve (drifts left with temperature!)
    ctx.strokeStyle = '#b42332'; ctx.lineWidth = 2.4; ctx.setLineDash([6, 4]); ctx.beginPath();
    for (let i = 0; i <= 160; i++) {
      const f = (i / 160) * 1000, mag = 1 / Math.sqrt(1 + Math.pow(f / analogFc, 6));
      const x = gx + (f / 1000) * gw, y = gb - mag * gh;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('Green Solid = Digital DSP (Locked at 500 Hz)', gx + 8, gt + 12);
    ctx.fillStyle = '#b42332'; ctx.fillText(`Red Dashed = Analog Circuit (Drifted to ${Math.round(analogFc)} Hz)`, gx + 8, gt + 27);
    document.getElementById('p8Caption').innerHTML = `<span>Temp: ${temp}°C</span><span>Digital Drift: 0.0% | Analog Drift: −${(((temp-25)/60)*18).toFixed(1)}%</span>`;
  }

  // ==================== x(t) vs x[n] ====================
  function updateP9() {
    const n = parseInt(document.getElementById('p9N').value, 10);
    const val = Math.sin(2 * Math.PI * 0.1 * n);
    document.getElementById('p9Badge').textContent = `n = ${n}`;
    document.getElementById('p9EqMain').innerHTML = `x[${n}] = x(${n} ms) = <strong style="color:#894800">${val.toFixed(2)}</strong>`;
    document.getElementById('p9EqSub').textContent = `Square brackets x[${n}] pull sample #${n} directly from the continuous curve x(t).`;
    document.getElementById('p9DynVal').innerHTML = `<strong>Inspecting n = ${n}:</strong> At time <em>t = ${n} ms</em>, the stored sequence value is <strong>x[${n}] = ${val.toFixed(2)}</strong>.`;
    document.getElementById('p9DynNote').innerHTML = `<strong>Key Rule:</strong> Notice <em>n</em> only jumps in whole integers (0, 1, 2&hellip;)—never decimals!`;
    drawP9();
  }
  function drawP9() {
    const res = setupCanvas(document.getElementById('canvasP9')); if (!res) return;
    const { ctx, w, h } = res, curN = parseInt(document.getElementById('p9N').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 10, 1.25);
    ctx.strokeStyle = 'rgba(56,189,248,0.45)'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 140; i++) { const n = (i / 140) * 10, x = xOf(n), y = yOf(Math.sin(2 * Math.PI * 0.1 * n)); i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
    for (let n = 0; n <= 10; n++) {
      const v = Math.sin(2 * Math.PI * 0.1 * n), isC = n === curN;
      drawStem(ctx, xOf(n), midY, yOf(v), isC ? '#894800' : '#00694e', isC ? 6.5 : 4.2, isC ? 3.4 : 2);
    }
    document.getElementById('p9Caption').innerHTML = `<span>Integer Index n = ${curN}</span><span>x[${curN}] = ${Math.sin(2*Math.PI*0.1*curN).toFixed(3)}</span>`;
  }

  // ==================== ANALOG, DISCRETE, DIGITAL ====================
  let p10Mode = 'analog';
  function setP10Mode(m) {
    p10Mode = m;
    document.getElementById('p10BtnA').className = m === 'analog' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p10BtnD').className = m === 'discrete' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p10BtnDig').className = m === 'digital' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    updateP10();
  }
  function updateP10() {
    const bits = parseInt(document.getElementById('p10Bits').value, 10), lvls = Math.pow(2, bits);
    document.getElementById('p10BitTxt').textContent = `${bits}-bit`;
    if (p10Mode === 'analog') {
      document.getElementById('p10EqMain').innerHTML = `<strong>Continuous-Time (Analog):</strong> Smooth x(t) in BOTH time &amp; amplitude.`;
      document.getElementById('p10EqSub').textContent = 'Infinite precision along both the horizontal (time) and vertical (height) axes.';
      document.getElementById('p10DynMode').innerHTML = `<strong>Viewing Analog:</strong> Smooth blue curve with no gaps and no rounding steps.`;
    } else if (p10Mode === 'discrete') {
      document.getElementById('p10EqMain').innerHTML = `<strong>Discrete-Time (Sampled):</strong> Integer n, but <em>exact</em> continuous heights!`;
      document.getElementById('p10EqSub').textContent = 'Time is chopped into snapshots, but amplitudes have NOT been rounded yet.';
      document.getElementById('p10DynMode').innerHTML = `<strong>Viewing Discrete-Time:</strong> Green stems sit right on the exact curve heights.`;
    } else {
      document.getElementById('p10EqMain').innerHTML = `<strong>Digital (${bits}-bit = ${lvls} levels):</strong> Sampled in time + Quantized in height!`;
      document.getElementById('p10EqSub').textContent = `Every dot is snapped to the nearest of ${lvls} horizontal grid levels (small rounding error!).`;
      document.getElementById('p10DynMode').innerHTML = `<strong>Viewing Digital (${bits}-bit):</strong> Yellow dots snap to ${lvls} grid levels—try sliding Bits up to 4!`;
    }
    drawP10();
  }
  function drawP10() {
    const res = setupCanvas(document.getElementById('canvasP10')); if (!res) return;
    const { ctx, w, h } = res, bits = parseInt(document.getElementById('p10Bits').value, 10), lvls = Math.pow(2, bits);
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
    document.getElementById('p10Caption').innerHTML = `<span>Mode: ${p10Mode.toUpperCase()}</span><span>${p10Mode==='digital' ? bits + '-bit (' + lvls + ' Amplitude Levels)' : 'Exact Continuous Amplitude'}</span>`;
  }

  // ==================== DETERMINISTIC VS RANDOM ====================
  let p11Rand = Array.from({ length: 25 }, () => (Math.random() * 2 - 1));
  function reseedP11() { p11Rand = Array.from({ length: 25 }, () => (Math.random() * 2 - 1)); drawP11(); }
  function updateP11() {
    const p = parseInt(document.getElementById('p11Noise').value, 10), r = p / 100;
    document.getElementById('p11Badge').textContent = `Noise: ${p}%`;
    document.getElementById('p11EqMain').innerHTML = `x[n] = ${(1-r).toFixed(2)} &middot; cos(0.2&pi;n) + <strong style="color:${p>0?'#894800':'#00694e'}">${r.toFixed(2)} &middot; Random[n]</strong>`;
    document.getElementById('p11EqSub').textContent = p === 0 ? '100% Deterministic: exact formula predicts every future sample!' : (p === 100 ? '100% Random: impossible to predict the next dot—click Re-Roll Noise!' : 'Mixed Signal: predictable pattern buried in random chance.');
    document.getElementById('p11DynMix').innerHTML = `<strong>Current Blend:</strong> ${100 - p}% Deterministic + ${p}% Random.`;
    document.getElementById('p11DynRes').innerHTML = p === 0 ? `<strong>Predictable:</strong> You can calculate x[1000] right now!` : `<strong>Unpredictable:</strong> Only statistics (mean, variance) describe the random part!`;
    drawP11();
  }
  function drawP11() {
    const res = setupCanvas(document.getElementById('canvasP11')); if (!res) return;
    const { ctx, w, h } = res, r = parseInt(document.getElementById('p11Noise').value, 10) / 100;
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 20, 1.3);
    for (let n = 0; n <= 20; n++) {
      const v = (1 - r) * Math.cos(0.2 * Math.PI * n) + r * p11Rand[n];
      drawStem(ctx, xOf(n), midY, yOf(v), r === 0 ? '#00694e' : (r === 1 ? '#b42332' : '#155ea5'), 4, 2);
    }
    document.getElementById('p11Caption').innerHTML = `<span>Deterministic: ${Math.round((1-r)*100)}%</span><span>Random: ${Math.round(r*100)}%</span>`;
  }

  // ==================== PERIODIC VS APERIODIC ====================
  let p12Case = 0;
  function setP12Case(c) {
    p12Case = c;
    [0, 1, 2].forEach(i => document.getElementById('p12B' + i).className = i === c ? (c === 2 ? 'experiment__action experiment__action--risk' : 'experiment__action experiment__action--primary') : 'experiment__action');
    const info = [
      { eq: 'ω₀/(2π) = (π/4)/(2π) = 1/8 (Rational!) → <strong style="color:#00694e">PERIODIC, N = 8</strong>', sub: 'Pattern repeats identically every 8 samples: x[n + 8] = x[n].', chk: '<strong>Check:</strong> Yellow dots mark identical peaks at n = 0, 8, 16!', res: '<strong>Verdict:</strong> <span class="dsp_lesson__result">Periodic!</span>' },
      { eq: 'ω₀/(2π) = (π/3)/(2π) = 1/6 (Rational!) → <strong style="color:#00694e">PERIODIC, N = 6</strong>', sub: 'Pattern repeats identically every 6 samples: x[n + 6] = x[n].', chk: '<strong>Check:</strong> Yellow dots mark identical peaks at n = 0, 6, 12, 18!', res: '<strong>Verdict:</strong> <span class="dsp_lesson__result">Periodic!</span>' },
      { eq: 'ω₀/(2π) = 1/(2π) ≈ 0.15915… (Irrational!) → <strong style="color:#b42332">APERIODIC!</strong>', sub: 'No integer N satisfies 1·N = 2πk, so the heights NEVER repeat!', chk: '<strong>Check:</strong> Look closely—no later sample ever returns to +1.000!', res: '<strong>Verdict:</strong> <span class="dsp_lesson__warning_term">Aperiodic!</span>' }
    ][c];
    document.getElementById('p12EqMain').innerHTML = info.eq;
    document.getElementById('p12EqSub').textContent = info.sub;
    document.getElementById('p12DynChk').innerHTML = info.chk;
    document.getElementById('p12DynRes').innerHTML = info.res;
    drawP12();
  }
  function drawP12() {
    const res = setupCanvas(document.getElementById('canvasP12')); if (!res) return;
    const { ctx, w, h } = res, w0 = [Math.PI / 4, Math.PI / 3, 1][p12Case], N = [8, 6, 0][p12Case];
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 18, 1.25);
    for (let n = 0; n <= 18; n++) {
      const v = Math.cos(w0 * n), isPer = N > 0 && n % N === 0;
      drawStem(ctx, xOf(n), midY, yOf(v), isPer ? '#894800' : (N > 0 ? '#00694e' : '#b42332'), isPer ? 5.8 : 4, 2.2);
    }
    document.getElementById('p12Caption').innerHTML = `<span>${N>0 ? 'Fundamental Period N = ' + N : 'No Integer Period Exists!'}</span><span>${N>0 ? 'x[n + ' + N + '] = x[n] ✓' : 'Aperiodic Sequence'}</span>`;
  }

  // ==================== ENERGY E PROGRESSIVE SLIDER ====================
  const p13Seq = [2, -1, 3, -2, 1, -1];
  function updateP13() {
    const N = parseInt(document.getElementById('p13N').value, 10);
    document.getElementById('p13Badge').textContent = `N = ${N}`;
    let terms = [], sum = 0;
    for (let i = 0; i < N; i++) {
      const v = p13Seq[i]; sum += v * v;
      terms.push(`(${v})²`);
    }
    document.getElementById('p13EqMain').innerHTML = `E = ${terms.join(' + ')} = <strong style="color:#00694e">${sum}</strong>`;
    document.getElementById('p13EqSub').textContent = `Last added sample: x[${N - 1}] = ${p13Seq[N - 1]} → adds (${p13Seq[N - 1]})² = +${p13Seq[N - 1] ** 2} to Energy!`;
    document.getElementById('p13DynTerm').innerHTML = `<strong>Including ${N} Sample${N>1?'s':''}:</strong> Latest bar <em>x[${N-1}] = ${p13Seq[N-1]}</em> contributes <strong>+${p13Seq[N-1]**2}</strong>.`;
    document.getElementById('p13DynTot').innerHTML = `<strong>Running Total Energy:</strong> <span class="dsp_lesson__result">E = ${sum}</span> (always positive and growing!).`;
    drawP13();
  }
  function drawP13() {
    const res = setupCanvas(document.getElementById('canvasP13')); if (!res) return;
    const { ctx, w, h } = res, N = parseInt(document.getElementById('p13N').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 5, 3.6);
    for (let i = 0; i < 6; i++) {
      const inc = i < N, col = inc ? (i === N - 1 ? '#894800' : '#00694e') : '#b6cbe1';
      drawStem(ctx, xOf(i), midY, yOf(p13Seq[i]), col, inc ? 5.5 : 3.5, inc ? 3 : 1.5);
      if (inc) {
        ctx.fillStyle = '#894800'; ctx.font = 'bold 10.5px monospace';
        ctx.fillText(`+${p13Seq[i]**2}`, xOf(i) - 8, p13Seq[i] >= 0 ? yOf(p13Seq[i]) - 10 : yOf(p13Seq[i]) + 16);
      }
    }
    document.getElementById('p13Caption').innerHTML = `<span>Samples Summed: n = 0 .. ${N - 1}</span><span>Total Energy E = ${p13Seq.slice(0,N).reduce((a,b)=>a+b*b,0)}</span>`;
  }

  // ==================== ENERGY VS POWER ====================
  let p14Mode = 'energy';
  function setP14Mode(m) {
    p14Mode = m;
    document.getElementById('p14BtnE').className = m === 'energy' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p14BtnP').className = m === 'power' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    if (m === 'energy') {
      document.getElementById('p14EqMain').innerHTML = `Finite Pulse: <strong style="color:#00694e">E = 1² + 2² + 2² + 1² = 10</strong> &nbsp;|&nbsp; P = 10 / &infin; = <strong>0</strong>`;
      document.getElementById('p14EqSub').textContent = 'Dies out to zero outside n = 0..3 → Classic ENERGY SIGNAL!';
      document.getElementById('p14DynType').innerHTML = `<strong>Classification:</strong> <span class="dsp_lesson__result">Energy Signal</span> (0 &lt; E &lt; &infin;, P = 0).`;
      document.getElementById('p14DynCalc').innerHTML = `<strong>Why P = 0:</strong> Spreading finite energy (10) across infinite time averages to zero!`;
    } else {
      document.getElementById('p14EqMain').innerHTML = `Forever Square Wave (&plusmn;2): E = &infin; &nbsp;|&nbsp; <strong style="color:#894800">P = (2² + (&minus;2)²)/2 = 4</strong>`;
      document.getElementById('p14EqSub').textContent = 'Repeats forever with amplitude ±2 → Classic POWER SIGNAL!';
      document.getElementById('p14DynType').innerHTML = `<strong>Classification:</strong> <span class="dsp_lesson__parameter">Power Signal</span> (E = &infin;, 0 &lt; P &lt; &infin;).`;
      document.getElementById('p14DynCalc').innerHTML = `<strong>Steady Strength:</strong> Every single sample delivers 2² = <strong>4</strong> units of average power!`;
    }
    drawP14();
  }
  function drawP14() {
    const res = setupCanvas(document.getElementById('canvasP14')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 10, 2.6);
    const pulse = { 0: 1, 1: 2, 2: 2, 3: 1 };
    for (let n = -4; n <= 10; n++) {
      const v = p14Mode === 'energy' ? (pulse[n] || 0) : (n % 2 === 0 ? 2 : -2);
      drawStem(ctx, xOf(n), midY, yOf(v), p14Mode === 'energy' ? (v ? '#00694e' : '#7994ae') : '#894800', 4.5, 2.4);
    }
    document.getElementById('p14Caption').innerHTML = p14Mode === 'energy' ? `<span>Energy Signal: E = 10, P = 0</span>` : `<span>Power Signal: E = ∞, Average Power P = 4</span>`;
  }

  // ==================== UNIT IMPULSE delta[n - k] ====================
  function updateP16() {
    const k = parseInt(document.getElementById('p16K').value, 10);
    const expr = k === 0 ? '&delta;[n]' : (k > 0 ? `&delta;[n &minus; ${k}]` : `&delta;[n + ${Math.abs(k)}]`);
    document.getElementById('p16Badge').textContent = `k = ${k}`;
    document.getElementById('p16EqMain').innerHTML = `x[n] = <strong style="color:#894800">${expr}</strong> &rArr; 1 at <strong>n = ${k}</strong>, 0 everywhere else!`;
    document.getElementById('p16EqSub').textContent = `Inside the bracket equals zero when n = ${k}.`;
    document.getElementById('p16DynPos').innerHTML = `<strong>Spike Location:</strong> Single stem of height <strong>1</strong> sits at <strong>n = ${k}</strong>.`;
    document.getElementById('p16DynJob').innerHTML = `<strong>Sifting Property:</strong> Multiplying any signal by ${expr} plucks out ONLY the value at <em>n = ${k}</em>!`;
    drawP16();
  }
  function drawP16() {
    const res = setupCanvas(document.getElementById('canvasP16')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt(document.getElementById('p16K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -5, 5, 1.35);
    for (let n = -5; n <= 5; n++) drawStem(ctx, xOf(n), midY, yOf(n === k ? 1 : 0), n === k ? '#894800' : '#7994ae', n === k ? 6 : 3.5, n === k ? 3.2 : 1.5);
    document.getElementById('p16Caption').innerHTML = `<span>Unit Impulse at n = ${k}</span><span>Height = 1, Energy E = 1</span>`;
  }

  // ==================== UNIT STEP u[n - k] ====================
  function updateP17() {
    const k = parseInt(document.getElementById('p17K').value, 10);
    const expr = k === 0 ? 'u[n]' : (k > 0 ? `u[n &minus; ${k}]` : `u[n + ${Math.abs(k)}]`);
    document.getElementById('p17Badge').textContent = `k = ${k}`;
    document.getElementById('p17EqMain').innerHTML = `x[n] = <strong style="color:#00694e">${expr}</strong> &rArr; 1 for <strong>n &ge; ${k}</strong>, 0 for n &lt; ${k}`;
    document.getElementById('p17EqSub').textContent = `Switch flips ON at n = ${k} and stays at 1 forever.`;
    document.getElementById('p17DynPos').innerHTML = `<strong>Switch-On Time:</strong> Turns ON at <strong>n = ${k}</strong>.`;
    document.getElementById('p17DynJob').innerHTML = `<strong>Power Signal:</strong> Since it stays 1 forever, E = &infin; and Average Power P = 0.5!`;
    drawP17();
  }
  function drawP17() {
    const res = setupCanvas(document.getElementById('canvasP17')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt(document.getElementById('p17K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 7, 1.35);
    for (let n = -4; n <= 7; n++) drawStem(ctx, xOf(n), midY, yOf(n >= k ? 1 : 0), n >= k ? '#00694e' : '#7994ae', n >= k ? 5 : 3.2, 2.5);
    document.getElementById('p17Caption').innerHTML = `<span>Unit Step Turning ON at n = ${k}</span><span>0 for n < ${k} | 1 for n ≥ ${k}</span>`;
  }

  // ==================== REAL EXPONENTIALS a^n u[n] ====================
  function updateP18() {
    const a = parseFloat(document.getElementById('p18A').value);
    document.getElementById('p18Badge').textContent = `a = ${a.toFixed(1)}`;
    const vals = [0, 1, 2, 3, 4].map(n => Math.pow(a, n).toFixed(2));
    document.getElementById('p18EqMain').innerHTML = `x[0..4] = [ <strong>${vals.join(', ')}</strong> ]`;
    const absA = Math.abs(a);
    let desc = '';
    if (absA < 1 && a > 0) desc = 'Smooth Exponential Decay (Stable, Finite Energy!)';
    else if (absA < 1 && a < 0) desc = 'Alternating Decay (Flips +/- while shrinking to 0!)';
    else if (absA === 0) desc = 'Single impulse at n = 0 (0⁰ = 1, then all zeros!)';
    else if (a === 1) desc = 'Constant Unit Step u[n] (1, 1, 1, 1…)';
    else if (a === -1) desc = 'Constant Alternating (+1, −1, +1, −1…)';
    else if (a > 1) desc = 'Unstable Exponential Growth (Explodes upward!)';
    else desc = 'Unstable Alternating Growth (Explodes +/-!)';
    document.getElementById('p18EqSub').textContent = desc;
    document.getElementById('p18DynBeh').innerHTML = `<strong>Behavior (a = ${a.toFixed(1)}):</strong> <span class="${absA>1?'dsp_lesson__warning_term':'dsp_lesson__result'}">${desc}</span>`;
    drawP18();
  }
  function drawP18() {
    const res = setupCanvas(document.getElementById('canvasP18')); if (!res) return;
    const { ctx, w, h } = res, a = parseFloat(document.getElementById('p18A').value);
    ctx.clearRect(0, 0, w, h);
    const maxV = Math.max(1.5, Math.min(6, Math.pow(Math.abs(a), 8)));
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -2, 8, maxV);
    for (let n = -2; n <= 8; n++) {
      const v = n < 0 ? 0 : Math.max(-maxV, Math.min(maxV, Math.pow(a, n)));
      drawStem(ctx, xOf(n), midY, yOf(v), n < 0 ? '#7994ae' : (Math.abs(a) > 1 ? '#b42332' : '#155ea5'), 4.5, 2.4);
    }
    document.getElementById('p18Caption').innerHTML = `<span>Base a = ${a.toFixed(1)}</span><span>${Math.abs(a)<1?'Stable Decay ✓':(Math.abs(a)===1?'Constant Amplitude':'Unstable Growth!')}</span>`;
  }

  // ==================== COMPLEX EXPONENTIAL SPINNING ARROW ====================
  function updateP19() {
    const n = parseInt(document.getElementById('p19N').value, 10), ang = (n * Math.PI) / 4;
    const re = Math.cos(ang), im = Math.sin(ang);
    document.getElementById('p19Badge').textContent = `n = ${n}`;
    document.getElementById('p19EqMain').innerHTML = `e<sup>j(${n}&pi;/4)</sup> = <strong style="color:#155ea5">${re.toFixed(2)}</strong> + j(<strong style="color:#00694e">${im.toFixed(2)}</strong>)`;
    document.getElementById('p19EqSub').textContent = `Angle = ${n * 45}° | Radius = √(${re.toFixed(2)}² + ${im.toFixed(2)}²) = 1.00 (Always on the unit circle!).`;
    document.getElementById('p19DynAng').innerHTML = `<strong>At Step n = ${n}:</strong> Clock hand points to <strong>${n * 45}&deg;</strong>.`;
    document.getElementById('p19DynProj').innerHTML = `<strong>Shadows:</strong> Real (cos) = <span class="dsp_lesson__concept">${re.toFixed(2)}</span> | Imag (sin) = <span class="dsp_lesson__result">${im.toFixed(2)}</span>.`;
    drawP19();
  }
  function drawP19() {
    const res = setupCanvas(document.getElementById('canvasP19')); if (!res) return;
    const { ctx, w, h } = res, n = parseInt(document.getElementById('p19N').value, 10), ang = (n * Math.PI) / 4;
    ctx.clearRect(0, 0, w, h);
    const cx = w * 0.30, cy = h * 0.52, R = Math.min(w * 0.20, h * 0.36);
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
    ctx.fillStyle = '#415975'; ctx.font = 'bold 10px sans-serif'; ctx.fillText('Real (cos)', cx + R - 10, cy + 15); ctx.fillText('Imag (sin)', cx - 26, cy - R - 16);
    // Right side: Real cos wave stems
    const rx = w * 0.58, rw = w * 0.38, rmid = h * 0.52;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(rx, rmid); ctx.lineTo(rx + rw, rmid); ctx.stroke();
    ctx.fillStyle = '#155ea5'; ctx.fillText('Real Projection: cos(πn/4)', rx, 18);
    for (let k = 0; k <= 8; k++) {
      const sx = rx + (k / 8) * rw, sy = rmid - Math.cos(k * Math.PI / 4) * (R * 0.85);
      drawStem(ctx, sx, rmid, sy, k === n ? '#894800' : '#155ea5', k === n ? 5.5 : 3.6, 2);
    }
    document.getElementById('p19Caption').innerHTML = `<span>Angle = ${n * 45}°</span><span>Unit Circle Radius = 1.00</span>`;
  }

  // ==================== DISCRETE-TIME SINUSOIDS ====================
  function updateP20() {
    const wMult = parseFloat(document.getElementById('p20W').value);
    document.getElementById('p20Badge').innerHTML = `&omega;0 = ${wMult.toFixed(2)}&pi;`;
    document.getElementById('p20EqMain').innerHTML = `x[n] = cos(${wMult.toFixed(2)}&pi; n)`;
    let note = '';
    if (wMult === 0) note = 'DC Flat Line: 1, 1, 1, 1… (Zero oscillation!)';
    else if (wMult === 1) note = 'FASTEST POSSIBLE DISCRETE WAVE: +1, −1, +1, −1…!';
    else if (wMult < 1) note = `Oscillating faster as ω₀ approaches π!`;
    else note = `PAST π! Visually slows down — matches ${(2 - wMult).toFixed(2)}π identically!`;
    document.getElementById('p20EqSub').textContent = note;
    document.getElementById('p20DynFreq').innerHTML = `<strong>Current &omega;<sub>0</sub> = ${wMult.toFixed(2)}&pi;:</strong> ${wMult===1?'Maximum speed (+1, &minus;1 flip-flop)!':(wMult>1?'Above &pi; — aliases back to '+(2-wMult).toFixed(2)+'&pi;!':'Below &pi; — unique frequency!')}`;
    document.getElementById('p20DynLook').innerHTML = `<strong>Takeaway:</strong> Discrete frequencies repeat every 2&pi; and fold around &pi;!`;
    drawP20();
  }
  function drawP20() {
    const res = setupCanvas(document.getElementById('canvasP20')); if (!res) return;
    const { ctx, w, h } = res, w0 = parseFloat(document.getElementById('p20W').value) * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 16, 1.25);
    for (let n = 0; n <= 16; n++) drawStem(ctx, xOf(n), midY, yOf(Math.cos(w0 * n)), w0 === Math.PI ? '#894800' : (w0 > Math.PI ? '#b42332' : '#00694e'), 4.5, 2.3);
    document.getElementById('p20Caption').innerHTML = `<span>ω₀ = ${(w0/Math.PI).toFixed(2)}π rad/sample</span><span>${w0===Math.PI?'Maximum Oscillation Speed!':(w0>Math.PI?'Alias of '+(2-w0/Math.PI).toFixed(2)+'π':'Unique Rate ✓')}</span>`;
  }

  // ==================== TIME SHIFTING x[n - k] ====================
  const baseSig = { 0: 1, 1: 2, 2: 1.5, 3: 0.5 };
  function updateP22() {
    const k = parseInt(document.getElementById('p22K').value, 10);
    const lbl = k === 0 ? 'x[n]' : (k > 0 ? `x[n &minus; ${k}]` : `x[n + ${Math.abs(k)}]`);
    document.getElementById('p22Badge').textContent = `k = ${k}`;
    document.getElementById('p22EqMain').innerHTML = `y[n] = <strong style="color:${k>0?'#00694e':(k<0?'#894800':'#155ea5')}">${lbl}</strong>`;
    document.getElementById('p22EqSub').textContent = k === 0 ? 'Unshifted original sequence (n = 0..3).' : (k > 0 ? `Delayed RIGHT by ${k} samples! Peak moved from n = 1 to n = ${1 + k}.` : `Advanced LEFT by ${Math.abs(k)} samples! Peak moved from n = 1 to n = ${1 + k}.`);
    document.getElementById('p22DynShift').innerHTML = k === 0 ? `<strong>Unshifted:</strong> Peak of height 2 sits at <strong>n = 1</strong>.` : (k > 0 ? `<strong>DELAYED (+${k}):</strong> Entire blue shape slides <strong>${k} steps RIGHT</strong>!` : `<strong>ADVANCED (${k}):</strong> Entire blue shape slides <strong>${Math.abs(k)} steps LEFT</strong>!`);
    document.getElementById('p22DynCheck').innerHTML = `<strong>Sanity Check:</strong> Plug <em>n = ${1 + k}</em> into ${lbl} &rArr; <em>x[1] = 2</em>!`;
    drawP22();
  }
  function drawP22() {
    const res = setupCanvas(document.getElementById('canvasP22')); if (!res) return;
    const { ctx, w, h } = res, k = parseInt(document.getElementById('p22K').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 8, 2.4);
    for (let n = -4; n <= 8; n++) {
      if (baseSig[n]) drawStem(ctx, xOf(n), midY, yOf(baseSig[n]), 'rgba(56,189,248,0.32)', 4, 2);
      const sv = baseSig[n - k] || 0;
      if (sv) drawStem(ctx, xOf(n), midY, yOf(sv), k > 0 ? '#00694e' : (k < 0 ? '#894800' : '#155ea5'), 5.2, 2.8);
    }
    document.getElementById('p22Caption').innerHTML = `<span>Faded Blue = Original x[n]</span><span>Shifted Peak at n = ${1 + k}</span>`;
  }

  // ==================== TIME REVERSAL x[-n] ====================
  let p23Mode = 'orig';
  function setP23Mode(m) {
    p23Mode = m;
    document.getElementById('p23BtnOrig').className = m === 'orig' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p23BtnFold').className = m === 'fold' ? 'experiment__action experiment__action--risk' : 'experiment__action';
    document.getElementById('p23BtnBoth').className = m === 'both' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    if (m === 'orig') {
      document.getElementById('p23EqMain').innerHTML = `x[n]: &nbsp; x[0]=1, x[1]=2, x[2]=1.5, x[3]=0.5`;
      document.getElementById('p23EqSub').textContent = 'Original causal sequence living on the positive side (n = 0, 1, 2, 3).';
      document.getElementById('p23DynMode').innerHTML = `<strong>Viewing Original x[n]:</strong> Lives on the right side of the mirror.`;
      document.getElementById('p23DynMap').innerHTML = `<strong>Click Folded x[&minus;n]</strong> to flip it across n = 0!`;
    } else if (m === 'fold') {
      document.getElementById('p23EqMain').innerHTML = `x[&minus;n]: &nbsp; y[0]=1, y[&minus;1]=2, y[&minus;2]=1.5, y[&minus;3]=0.5`;
      document.getElementById('p23EqSub').textContent = 'Every positive index n jumped to −n (perfect mirror image!).';
      document.getElementById('p23DynMode').innerHTML = `<strong>Viewing Folded x[&minus;n]:</strong> Played backwards across the mirror!`;
      document.getElementById('p23DynMap').innerHTML = `<strong>Notice:</strong> The stem at <strong>n = 0</strong> didn't move at all!`;
    } else {
      document.getElementById('p23EqMain').innerHTML = `Overlay: Blue = x[n] &nbsp;|&nbsp; Red = x[&minus;n]`;
      document.getElementById('p23EqSub').textContent = 'Symmetric mirror reflection across the vertical dashed line at n = 0!';
      document.getElementById('p23DynMode').innerHTML = `<strong>Overlay View:</strong> Compare both sides of the mirror simultaneously!`;
      document.getElementById('p23DynMap').innerHTML = `<strong>Mapping:</strong> +1 &harr; &minus;1, +2 &harr; &minus;2, +3 &harr; &minus;3!`;
    }
    drawP23();
  }
  function drawP23() {
    const res = setupCanvas(document.getElementById('canvasP23')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -4, 4, 2.4);
    for (let n = -4; n <= 4; n++) {
      if ((p23Mode === 'orig' || p23Mode === 'both') && baseSig[n]) drawStem(ctx, xOf(n), midY, yOf(baseSig[n]), '#155ea5', 5, 2.6);
      if ((p23Mode === 'fold' || p23Mode === 'both') && baseSig[-n]) drawStem(ctx, xOf(n) + (p23Mode==='both'&&n===0?4:0), midY, yOf(baseSig[-n]), '#b42332', 5, 2.6);
    }
    document.getElementById('p23Caption').innerHTML = `<span>Mirror Axis: n = 0</span><span>${p23Mode==='orig'?'Original x[n]':(p23Mode==='fold'?'Reversed x[−n]':'Both Overlaid')}</span>`;
  }

  // ==================== SCALING & ADDITION ====================
  const x1Arr = [1, 1, 1, 1, 0, 0, 0, 0], x2Arr = [0, 0.5, 1, 1.5, 1, 0.5, 0, 0];
  function updateP24() {
    const A = parseFloat(document.getElementById('p24A').value), B = parseFloat(document.getElementById('p24B').value);
    document.getElementById('p24ATxt').textContent = A.toFixed(1);
    document.getElementById('p24BTxt').textContent = B.toFixed(1);
    document.getElementById('p24EqMain').innerHTML = `y[n] = (${A.toFixed(1)}) x<sub>1</sub>[n] + (${B.toFixed(1)}) x<sub>2</sub>[n]`;
    const y2 = (A * x1Arr[2] + B * x2Arr[2]).toFixed(2);
    document.getElementById('p24EqSub').textContent = `Example at n = 2: (${A.toFixed(1)})(1) + (${B.toFixed(1)})(1) = ${y2}.`;
    document.getElementById('p24DynKnobs').innerHTML = `<strong>Mixer Knobs:</strong> Gain A = <strong>${A.toFixed(1)}</strong>, Gain B = <strong>${B.toFixed(1)}</strong>.`;
    document.getElementById('p24DynRes').innerHTML = (A < 0 || B < 0) ? `<strong>Negative Gain!</strong> Flips that track upside-down (phase inversion)!` : `<strong>Sample-by-Sample Sum:</strong> Green stems = scaled blue + scaled yellow at each <em>n</em>!`;
    drawP24();
  }
  function drawP24() {
    const res = setupCanvas(document.getElementById('canvasP24')); if (!res) return;
    const { ctx, w, h } = res, A = parseFloat(document.getElementById('p24A').value), B = parseFloat(document.getElementById('p24B').value);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, 0, 7, 3.2);
    for (let n = 0; n <= 7; n++) {
      drawStem(ctx, xOf(n) - 5, midY, yOf(A * x1Arr[n]), 'rgba(56,189,248,0.45)', 3.2, 1.8);
      drawStem(ctx, xOf(n) + 5, midY, yOf(B * x2Arr[n]), 'rgba(251,191,36,0.45)', 3.2, 1.8);
      drawStem(ctx, xOf(n), midY, yOf(A * x1Arr[n] + B * x2Arr[n]), '#00694e', 5.2, 2.8);
    }
    document.getElementById('p24Caption').innerHTML = `<span>Blue = A·x₁ | Yellow = B·x₂</span><span>Green = Combined Sum y[n]</span>`;
  }

  // ==================== IMPULSE DECOMPOSITION ====================
  const decSeq = [1.5, 2.5, -1.0, 2.0, 0.5];
  function updateP25() {
    const M = parseInt(document.getElementById('p25M').value, 10);
    document.getElementById('p25Badge').textContent = `Terms: ${M} / 5`;
    const parts = [];
    for (let k = 0; k < M; k++) {
      const v = decSeq[k], sign = k === 0 ? '' : (v >= 0 ? ' + ' : ' &minus; '), absV = Math.abs(v).toFixed(1);
      const dStr = k === 0 ? '&delta;[n]' : `&delta;[n&minus;${k}]`;
      parts.push(`${sign}${k === 0 && v < 0 ? '&minus;' : ''}${absV}${dStr}`);
    }
    document.getElementById('p25EqMain').innerHTML = `x<sub>built</sub>[n] = <strong style="color:#894800">${parts.join('')}</strong>`;
    document.getElementById('p25EqSub').textContent = M === 5 ? '100% REBUILT! Every single sample of x[n] is now represented as a weighted shifted impulse!' : `Added brick #${M} at k = ${M - 1} (height ${decSeq[M - 1]}). Click + to add the next impulse!`;
    document.getElementById('p25DynTerm').innerHTML = `<strong>Latest Brick (k = ${M - 1}):</strong> <em>(${decSeq[M - 1]}) &middot; &delta;[n ${M - 1 === 0 ? '' : '&minus; ' + (M - 1)}]</em> snapped into place!`;
    document.getElementById('p25DynWhy').innerHTML = M === 5 ? `<strong>Complete!</strong> Now you see why <em>x[n] = &Sigma; x[k]&delta;[n&minus;k]</em> works for ANY discrete signal!` : `<strong>Progress:</strong> ${M} of 5 Lego impulses added.`;
    drawP25();
  }
  function drawP25() {
    const res = setupCanvas(document.getElementById('canvasP25')); if (!res) return;
    const { ctx, w, h } = res, M = parseInt(document.getElementById('p25M').value, 10);
    ctx.clearRect(0, 0, w, h);
    const { xOf, yOf, midY } = drawStemAxes(ctx, w, h, -1, 5, 3.0);
    for (let k = 0; k < 5; k++) {
      // Ghost outline of target
      drawStem(ctx, xOf(k), midY, yOf(decSeq[k]), 'rgba(148,163,184,0.22)', 4, 2);
      if (k < M) drawStem(ctx, xOf(k), midY, yOf(decSeq[k]), k === M - 1 ? '#894800' : '#00694e', k === M - 1 ? 6.5 : 5, 3);
    }
    document.getElementById('p25Caption').innerHTML = `<span>Impulses Snapped In: ${M} / 5</span><span>${M===5?'Full Signal Reconstructed ✓':'Press + to snap next impulse!'}</span>`;
  }

  // ==================== QUIZZES & SCENARIOS ====================
  function checkQuiz(btn, qid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + qid); fb.style.color = ok ? '#00694e' : '#b42332';
    const m = {
      c1: ok ? 'Correct! Digital = Sampled in time + Quantized in amplitude.' : 'Remember Page ' + topicPosition('dcb60e') + ': Discrete-time has exact heights; Digital adds quantization!',
      c2: ok ? 'Correct! 4 + 1 + 9 = 14 (squaring makes −1 positive!).' : 'Square every number before adding: 2² + (−1)² + 3²!',
      c3: ok ? 'Spot on! |−0.5| < 1 decays to 0 while negative sign flips +/−.' : 'Check Page ' + topicPosition('835898') + ': negative base alternates signs, |a| < 1 shrinks!',
      c4: ok ? 'Correct! ω₀ = π flips +1, −1, +1, −1 every single sample!' : 'Check Page ' + topicPosition('e2b8f6') + ': ω₀ = 2π is just a flat line of 1s!'
    };
    fb.textContent = m[qid];
  }
  function checkScen(btn, sid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + sid); fb.style.color = ok ? '#00694e' : '#b42332';
    const m = {
      s1: ok ? 'Correct! DSP gives 100% reproducibility and zero temperature/aging drift.' : 'Analog RC components drift with heat and age across units!',
      s2: ok ? 'Correct! Minus shifts RIGHT (delay).' : 'Careful! x[n + 3] advances LEFT; x[n − 3] delays RIGHT!',
      s3: ok ? 'Correct! u[n] is 0 for n < 0 and 1 for n ≥ 0.' : 'δ[n] would erase everything except n = 0!',
      s4: ok ? 'Correct! Forever periodic waves have infinite E, so we use Average Power P.' : 'A forever wave has infinite total energy—use Average Power P!'
    };
    fb.textContent = m[sid];
  }
  function checkExit(btn, eid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + eid); fb.style.color = ok ? '#00694e' : '#b42332';
    if (eid === 'e1') fb.textContent = ok ? 'Correct! Analog anti-aliasing filter protects the ADC.' : 'Protection must sit physically BEFORE the ADC!';
    if (eid === 'e2') fb.textContent = ok ? 'Correct! 3 · δ[0] = 3 · 1 = 3.' : 'At n = 2, δ[2−2] = δ[0] = 1, multiplied by 3 = 3!';
    if (eid === 'e3') fb.textContent = ok ? 'Correct! Impulse decomposition directly unlocks Convolution!' : 'Remember Page ' + topicPosition('9817bc') + ': summing impulse responses IS Convolution!';
  }
  const finalAns = {};
  function checkFinal(btn, qid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    finalAns[qid] = ok;
    document.getElementById('finalScore').textContent = `Score: ${Object.values(finalAns).filter(Boolean).length} / 6`;
    const fb = document.getElementById('fb-' + qid); fb.style.color = ok ? '#00694e' : '#b42332';
    const m = {
      f1: ok ? 'Correct! Exact math never drifts.' : 'DSP still needs an ADC, but wins on flexibility & zero drift.',
      f2: ok ? 'Correct! Discrete-time (not yet quantized).' : 'Integer index n = Discrete-time.',
      f3: ok ? 'Correct! 1/(2π) is irrational → aperiodic!' : 'Discrete cos(ω₀n) needs ω₀/(2π) rational!',
      f4: ok ? 'Correct! Subtracting u[n−1] leaves only n = 0!' : 'Check Page ' + topicPosition('4f5b3d') + ': u[n] − u[n−1] = δ[n].',
      f5: ok ? 'Correct! Plus shifts LEFT (advance).' : 'Remember: minus = right, plus = left!',
      f6: ok ? 'Correct! Sum of weighted, shifted impulses!' : 'Uses shifted impulses δ[n − k], not u[n]!'
    };
    fb.textContent = m[qid];
  }

  // ==================== REDRAW & MASTER ANIMATION LOOP ====================
  function redrawCurrent() {
    const map = {
      1: drawP2, 2: drawApp1, 3: drawApp2, 4: drawApp3, 5: drawApp4, 7: drawP8,
      8: drawP9, 9: drawP10, 10: drawP11, 11: drawP12, 12: drawP13, 13: drawP14,
      15: drawP16, 16: drawP17, 17: drawP18, 18: drawP19, 19: drawP20,
      21: drawP22, 22: drawP23, 23: drawP24, 24: drawP25
    };
    if (map[currentSlide]) map[currentSlide]();
  }

  let lastTs = 0;
  function animLoop(ts) {
    if (!lastTs) lastTs = ts;
    const dt = Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    if (currentSlide === 2 && appState.a1.play) { appState.a1.t += dt * parseFloat(document.getElementById('a1Spd').value); drawApp1(); }
    if (currentSlide === 3 && appState.a2.play) { appState.a2.t += dt * parseFloat(document.getElementById('a2Spd').value); drawApp2(); }
    if (currentSlide === 4 && appState.a3.play) { appState.a3.t += dt; drawApp3(); }
    if (currentSlide === 5 && appState.a4.play) { appState.a4.t += dt; drawApp4(); }
    requestAnimationFrame(animLoop);
  }

  // Initialize all slides
  updateP2(); syncTrBtns('a1'); syncTrBtns('a2'); updateApp1(); updateApp2(); updateApp3(); updateApp4();
  selectPipe(0); updateP8(); updateP9(); setP10Mode('analog'); updateP11(); setP12Case(0);
  updateP13(); setP14Mode('energy'); updateP16(); updateP17(); updateP18(); updateP19();
  updateP20(); updateP22(); setP23Mode('orig'); updateP24(); updateP25();

  window.addEventListener('resize', redrawCurrent);
  requestAnimationFrame(animLoop);

;(()=>{
 const titles=SLIDE_DATA.map(s=>s.focus);
 const frame=LectureFrame.mount({labels:titles,fingerprints:SLIDE_DATA.map(s=>s.slide_fp)});
 const name=document.title;
 window.SeamlessApp={total:titles.length,titles,
 captureInitialPreviews(){return Array.from(slides,s=>{
   const p=dspStage.cloneNode(false);p.removeAttribute('id');
   const deck=document.createElement('div');deck.className='dsp_lesson__topics';p.append(deck);
   const copy=s.cloneNode(true);copy.classList.add('dsp_lesson__topic--active');deck.append(copy);
   p.querySelectorAll('[id]').forEach(el=>el.removeAttribute('id'));
   return p;
 })},
 syncRoute(){
   const i=frame.index(),s=SLIDE_DATA[i];
   frame.update(i,{heading:SLIDE_HEADINGS[i],docTitle:name+' — '+(i+1)});
   document.body.dataset.slide=i+1;
   dspStage.dataset.slideId=s.slide_id;dspStage.dataset.slideFp=s.slide_fp;
   activateSource(i);
 }};
})();

  // D48: CSS may ellipsize a long frame title on compact viewports; retain
  // the full route title as its native accessible tooltip.
  (() => {
    const syncTitle = () => document.querySelectorAll('.topbar a.brand').forEach((brand) => {
      const label = Array.from(brand.children, el => el.textContent.trim()).join(' — ');
      if (label) brand.title = label;
    });
    new MutationObserver(syncTitle).observe(document.documentElement, { childList: true, characterData: true, subtree: true });
    document.addEventListener('DOMContentLoaded', syncTitle);
    syncTitle();
  })();
