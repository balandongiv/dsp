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
    "Why Learn This? (Industrial Uses)",
    "Bird Mystery: 20 Hz vs. 180 Hz",
    "App 1: Motor Housing Vibration",
    "App 2: Audio & Acoustic Capture",
    "App 3: Solar PV Inverter Ripple",
    "App 4: Spinning Wheels & MCUs",
    "The 4-Stage Acquisition Chain",
    "Symbol Decoder: f vs. T",
    "Symbol Decoder: fs & Ts",
    "Sample Count N = fs · D",
    "Myth: Recording Longer Fixes Aliasing?",
    "Nyquist Frequency fN = fs/2",
    "Strict fs > 2B (Phase Trap)",
    "Band Limitation & Guard Space",
    "Parts 1–2 Checkpoint",
    "What Is Aliasing? (Imposter)",
    "Cosine Sample Equality Proof",
    "Accordion Alias Folding Rule",
    "3 Classic Worked Examples",
    "Irreversible Ambiguity (ADC)",
    "Prefiltering Before Downsampling",
    "Analogue Antialias Filter",
    "Comparator: 800 vs 1000 vs 5000 Hz",
    "Case 1: Motor Housing Vibration",
    "Cases 2–3: PV Ripple & Acoustics",
    "Engineering Decision Lab",
    "Connection to Electives",
    "5 Misconceptions Busted",
    "Exam-Ready Master Cheat Sheet",
    "In-Class Exit Ticket",
    "Final 6-Question Mastery Quiz"
  ];

  const jumpSel = document.getElementById('jumpSel');
  slideTitles.forEach((t, i) => {
    const opt = document.createElement('option');
    opt.value = i; opt.textContent = t;
    jumpSel.appendChild(opt);
  });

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


  });

  function changeVal(id, delta, cb) {
    const el = document.getElementById(id);
    const mn = parseFloat(el.min), mx = parseFloat(el.max), cur = parseFloat(el.value);
    const nxt = Math.round(Math.max(mn, Math.min(mx, cur + delta)) * 100) / 100;
    if (nxt !== cur) { el.value = nxt; cb(); }
  }

  function setupCanvas(canvas) {
    if (!canvas) return null;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    return { ctx, w: rect.width, h: rect.height };
  }

  function calcAlias(f, fs) {
    const k = Math.round(f / fs);
    return { k, fa: Math.abs(f - k * fs) };
  }

  // ==================== MOTOR VIBRATION DEMO ====================
  function updateP2() {
    const fs = parseInt(document.getElementById('p2Fs').value, 10);
    const fTrue = 180;
    const { fa } = calcAlias(fTrue, fs);
    const aliased = fTrue > fs / 2;
    document.getElementById('p2Badge').textContent = `fs = ${fs} Hz`;
    document.getElementById('p2EqMain').innerHTML = aliased
      ? `True: <strong>180 Hz</strong> &rarr; Nyquist f<sub>N</sub> = ${fs/2} Hz &rarr; <strong style="color:#b42332">Fake Alias = ${fa} Hz!</strong>`
      : `True: <strong>180 Hz</strong> &rarr; Nyquist f<sub>N</sub> = ${fs/2} Hz &rarr; <strong style="color:#00694e">True 180 Hz Captured!</strong>`;
    document.getElementById('p2EqSub').textContent = aliased
      ? `Clock (${fs} Hz) is too slow! Connect-the-dots invents a fake ${fa} Hz oscillation.`
      : `Clock (${fs} Hz > 360 Hz) is fast enough to capture the real 180 Hz motor vibration.`;
    document.getElementById('p2DynEffect').innerHTML = aliased
      ? `<strong>Right now (f<sub>s</sub> = ${fs} Hz):</strong> <span class="dsp_lesson__warning_term">ALIASING!</span> The red line tricks you into seeing a fake <strong>${fa} Hz</strong> shake.`
      : `<strong>Right now (f<sub>s</sub> = ${fs} Hz):</strong> <span class="dsp_lesson__result">SAFE!</span> Snapshots faithfully track the real 180 Hz motion.`;
    drawP2();
  }
  function drawP2() {
    const res = setupCanvas(document.getElementById('canvasP2')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('p2Fs').value, 10), fTrue = 180;
    const { fa } = calcAlias(fTrue, fs), aliased = fTrue > fs / 2;
    ctx.clearRect(0, 0, w, h);
    const Tview = 0.05, padX = 24, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Blue (faded) = Real 180 Hz Motor Shake  |  Yellow Dots = ADC Snapshots  |  Red/Green = Apparent Wave', 14, 18);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();

    // True 180 Hz wave
    ctx.strokeStyle = 'rgba(56,189,248,0.38)'; ctx.lineWidth = 1.6; ctx.beginPath();
    for (let i = 0; i <= 260; i++) {
      const t = (i / 260) * Tview, x = padX + (i / 260) * plotW, y = midY - Math.cos(2 * Math.PI * fTrue * t) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Apparent wave
    ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i <= 260; i++) {
      const t = (i / 260) * Tview, x = padX + (i / 260) * plotW, y = midY - Math.cos(2 * Math.PI * fa * t) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Sample dots
    const nMax = Math.floor(Tview * fs);
    for (let n = 0; n <= nMax; n++) {
      const t = n / fs, x = padX + (t / Tview) * plotW, y = midY - Math.cos(2 * Math.PI * fTrue * t) * amp;
      ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(x, y, 4.2, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p2Caption').innerHTML = `<span>Window: 50 ms | Dots: ${nMax + 1}</span><span>${aliased ? 'FAKE ALIAS: ' + fa + ' Hz' : 'TRUE CAPTURE: 180 Hz'}</span>`;
  }

  // ==================== BLINKING-EYE BIRD ANIMATION (20 Hz vs 180 Hz) ====================
  let p3Mode = 'blink'; // 'blink' or 'open'
  let p3Playing = true;
  let p3SimTime = 0;    // physical seconds (e.g. 0.005 s = 5 ms)
  let p3LastTs = 0;
  let p3SnapIndex = 0;
  let p3FlashAlpha = 1.0;

  function setP3Mode(m) {
    p3Mode = m;
    document.getElementById('p3BtnBlink').className = m === 'blink' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p3BtnOpen').className = m === 'open' ? 'experiment__action experiment__action--risk' : 'experiment__action';
    if (m === 'blink') {
      document.getElementById('p3DynView').innerHTML = `<strong>Blink Mode (f<sub>s</sub> = 200 Hz):</strong> Your eyes only flash open every <strong>5 ms</strong>—between blinks, you see nothing!`;
      document.getElementById('p3DynVerdict').innerHTML = `<strong>Look at the Yellow Line:</strong> Every time your eyes open, BOTH birds' wing tips sit at the <strong>EXACT SAME height</strong>!`;
    } else {
      document.getElementById('p3DynView').innerHTML = `<strong>Eyes Wide Open (Slow-Mo Reality!):</strong> Now watch what actually happens between the 5 ms blinks!`;
      document.getElementById('p3DynVerdict').innerHTML = `<strong>Aha Moment!</strong> The blue Hummingbird flaps <strong>9&times; faster</strong> (180 Hz vs 20 Hz), yet meets the green Slow Bird on every single 5 ms flash!`;
    }
    drawP3();
  }

  function toggleP3Play() {
    p3Playing = !p3Playing;
    document.getElementById('p3PlayBtn').textContent = p3Playing ? 'Pause' : 'Play';
  }

  function updateP3Speed() {
    const spd = parseFloat(document.getElementById('p3Spd').value);
    document.getElementById('p3SpdBadge').innerHTML = `${spd.toFixed(2).replace(/\.00$/, '.0')}&times;`;
  }

  function stepP3Blink() {
    p3Playing = false;
    document.getElementById('p3PlayBtn').textContent = 'Play';
    p3SnapIndex = (p3SnapIndex + 1) % 20;
    p3SimTime = p3SnapIndex * 0.005; // exact multiple of 5 ms
    p3FlashAlpha = 1.0;
    drawP3();
  }

  function drawBird(ctx, cx, cy, wingYNorm, colorBody, colorWing, facingRight, isHummingbird) {
    const wingSpan = isHummingbird ? 42 : 52;
    const tipY = cy - wingYNorm * 46;
    const dir = facingRight ? 1 : -1;

    ctx.save();
    // Back wing (slightly darker for 3D depth)
    ctx.strokeStyle = colorWing;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = isHummingbird ? 5 : 7;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx - dir * 4, cy - 2);
    ctx.quadraticCurveTo(cx - dir * 16, (cy + tipY) / 2 - 8, cx - dir * (wingSpan * 0.72), tipY + 4);
    ctx.stroke();
    ctx.globalAlpha = 1.0;

    // Tail feathers
    ctx.fillStyle = colorWing;
    ctx.beginPath();
    ctx.moveTo(cx - dir * 18, cy);
    ctx.lineTo(cx - dir * 34, cy - 8);
    ctx.lineTo(cx - dir * 30, cy + 5);
    ctx.closePath();
    ctx.fill();

    // Body
    ctx.fillStyle = colorBody;
    ctx.beginPath();
    ctx.ellipse(cx, cy, isHummingbird ? 17 : 21, isHummingbird ? 10 : 12, 0, 0, Math.PI * 2);
    ctx.fill();

    // Head
    const hx = cx + dir * (isHummingbird ? 16 : 19), hy = cy - 7;
    ctx.beginPath();
    ctx.arc(hx, hy, isHummingbird ? 8 : 10, 0, Math.PI * 2);
    ctx.fill();

    // Beak (long thin needle beak for hummingbird!)
    ctx.fillStyle = '#894800';
    ctx.beginPath();
    ctx.moveTo(hx + dir * 7, hy - 2);
    ctx.lineTo(hx + dir * (isHummingbird ? 26 : 18), hy + 1);
    ctx.lineTo(hx + dir * 7, hy + 3);
    ctx.closePath();
    ctx.fill();

    // Bird eye
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(hx + dir * 3, hy - 2, 2.2, 0, Math.PI * 2);
    ctx.fill();

    // Front wing (main articulated wing whose tip sits at exact cos height!)
    const tipX = cx - dir * wingSpan;
    ctx.strokeStyle = colorWing;
    ctx.lineWidth = isHummingbird ? 6 : 8;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(cx, cy - 1);
    ctx.quadraticCurveTo(cx - dir * (wingSpan * 0.45), (cy + tipY) / 2 - 10, tipX, tipY);
    ctx.stroke();

    // Glowing wing-tip tracker dot
    ctx.fillStyle = '#894800';
    ctx.beginPath();
    ctx.arc(tipX, tipY, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.restore();
    return { tipX, tipY };
  }

  function drawEyeIcon(ctx, cx, cy, openness) {
    ctx.save();
    ctx.strokeStyle = openness > 0.4 ? '#894800' : '#516781';
    ctx.lineWidth = 2.2;
    ctx.fillStyle = openness > 0.4 ? 'rgba(251,191,36,0.14)' : '#f5f9fe';
    const ry = Math.max(1.5, 11 * openness);
    ctx.beginPath();
    ctx.ellipse(cx, cy, 20, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (openness > 0.35) {
      ctx.fillStyle = '#155ea5';
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(6, ry * 0.8), 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(2.5, ry * 0.4), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawP3() {
    const res = setupCanvas(document.getElementById('canvasP3')); if (!res) return;
    const { ctx, w, h } = res;
    ctx.clearRect(0, 0, w, h);

    // In Blink Mode, freeze birds at the most recent 5 ms snapshot; in Open Mode, show continuous slow-mo!
    const snapTime = Math.floor(p3SimTime / 0.005 + 1e-9) * 0.005;
    const curN = Math.round(snapTime / 0.005);
    const displayT = p3Mode === 'blink' ? snapTime : p3SimTime;

    const ySlow = Math.cos(2 * Math.PI * 20 * displayT);
    const yFast = Math.cos(2 * Math.PI * 180 * displayT);
    const isAtFlash = p3Mode === 'blink' || p3FlashAlpha > 0.35;

    // Background sky divider
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(w / 2, 42); ctx.lineTo(w / 2, h - 18); ctx.stroke();
    ctx.setLineDash([]);

    // Reference height lines (-1, 0, +1)
    const birdY = h * 0.56;
    [birdY - 46, birdY, birdY + 46].forEach((gy, idx) => {
      ctx.strokeStyle = idx === 1 ? '#b6cbe1' : 'rgba(51,65,85,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(18, gy); ctx.lineTo(w - 18, gy); ctx.stroke();
    });

    // Bird titles
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 12px sans-serif';
    ctx.fillText('Slow Bird (20 Hz = 20 flaps/s)', 20, 22);
    ctx.fillStyle = '#155ea5';
    ctx.fillText('Fast Hummingbird (180 Hz = 180 flaps/s)', w / 2 + 16, 22);

    // Draw both birds!
    const leftBird = drawBird(ctx, w * 0.28, birdY, ySlow, '#10b981', '#00694e', true, false);
    const rightBird = drawBird(ctx, w * 0.72, birdY, yFast, '#0284c7', '#155ea5', false, true);

    // Height readouts next to each bird
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 11px monospace';
    ctx.fillText(`Wing: ${ySlow >= 0 ? '+' : ''}${ySlow.toFixed(2)}`, 20, h - 10);
    ctx.fillStyle = '#155ea5';
    ctx.fillText(`Wing: ${yFast >= 0 ? '+' : ''}${yFast.toFixed(2)}`, w / 2 + 16, h - 10);

    // Yellow laser alignment line whenever wings match (on every 5 ms snapshot!)
    const matchDiff = Math.abs(ySlow - yFast);
    if (matchDiff < 0.08 || (p3Mode === 'blink')) {
      ctx.save();
      ctx.strokeStyle = `rgba(251, 191, 36, ${p3Mode === 'blink' ? 0.9 : Math.max(0.35, p3FlashAlpha)})`;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(leftBird.tipX, leftBird.tipY);
      ctx.lineTo(rightBird.tipX, rightBird.tipY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#894800';
      ctx.font = 'bold 11px sans-serif';
      ctx.fillText('SAME HEIGHT AT BLINK!', w / 2 - 64, leftBird.tipY - 8);
      ctx.restore();
    }

    // In Blink Mode, dim the screen slightly between flashes to mimic closing eyelids!
    if (p3Mode === 'blink' && p3Playing && p3FlashAlpha < 0.32) {
      ctx.fillStyle = `rgba(11, 18, 32, ${(0.32 - p3FlashAlpha) * 2.5})`;
      ctx.fillRect(0, 32, w, h - 32);
      ctx.fillStyle = '#415975';
      ctx.font = 'bold 13px sans-serif';
      ctx.fillText('Eyes Closed (Between 5 ms Snapshots)…', w / 2 - 122, h * 0.56);
    }

    // Animated Eye Indicator at top center
    const eyeOpen = p3Mode === 'open' ? 1.0 : Math.max(0.08, p3FlashAlpha);
    drawEyeIcon(ctx, w / 2, 22, eyeOpen);

    // Update live equation & caption readouts
    const tMs = (displayT * 1000).toFixed(1);
    if (p3Mode === 'blink') {
      document.getElementById('p3EqMain').innerHTML = `Blink #${curN} (t = ${(curN * 5)} ms): &nbsp; Slow Bird = <strong style="color:#00694e">${ySlow.toFixed(2)}</strong> &nbsp;===&nbsp; Hummingbird = <strong style="color:#155ea5">${yFast.toFixed(2)}</strong>`;
      document.getElementById('p3EqSub').textContent = `Exact match at every 5 ms snapshot! Your eye cannot tell them apart.`;
    } else {
      const sameNow = matchDiff < 0.08;
      document.getElementById('p3EqMain').innerHTML = `t = ${tMs} ms: &nbsp; Slow (20 Hz) = <strong style="color:#00694e">${ySlow.toFixed(2)}</strong> &nbsp;|&nbsp; Fast (180 Hz) = <strong style="color:#155ea5">${yFast.toFixed(2)}</strong>`;
      document.getElementById('p3EqSub').innerHTML = sameNow
        ? `<strong style="color:#894800">FLASH AT ${curN * 5} ms — BOTH WINGS MEET AT THE EXACT SAME HEIGHT!</strong>`
        : `Between blinks, the hummingbird flaps wildly (9 flaps per 1 slow flap)!`;
    }
    document.getElementById('p3Caption').innerHTML = `<span>Snapshot n = ${curN} (t = ${tMs} ms)</span><span>${p3Mode === 'blink' ? 'Blink Mode: Both Birds Look Identical!' : 'Slow-Mo Reality: 9× Faster Hummingbird!'}</span>`;
  }


  // ==================== NEW SLIDE 4 (index 3): MOTOR HOUSING VIBRATION (4-TRACK + OVERLAY) ====================
  let n1Play = true, n1Time = 0;
  let n1Tracks = [true, true, true, true], n1Overlay = false;

  function syncN1Buttons() {
    const cls = ['signal_tracks__toggle--input', 'signal_tracks__toggle--interference', 'signal_tracks__toggle--selected', 'signal_tracks__toggle--output'];
    for (let i = 0; i < 4; i++) {
      document.getElementById('n1Tb' + i).className = (!n1Overlay && n1Tracks[i]) ? ('signal_tracks__toggle ' + cls[i]) : 'signal_tracks__toggle';
    }
    document.getElementById('n1TbAll').className = (!n1Overlay && n1Tracks.every(Boolean)) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n1TbOv').className = n1Overlay ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
  }
  function toggleN1Track(i) {
    if (n1Overlay) { n1Overlay = false; n1Tracks = [false, false, false, false]; n1Tracks[i] = true; }
    else {
      n1Tracks[i] = !n1Tracks[i];
      if (!n1Tracks.some(Boolean)) n1Tracks[i] = true; // keep at least 1 track visible
    }
    syncN1Buttons(); drawNew1();
  }
  function setN1Preset(mode) {
    if (mode === 'overlay') { n1Overlay = true; }
    else { n1Overlay = false; n1Tracks = [true, true, true, true]; }
    syncN1Buttons(); drawNew1();
  }
  function toggleNew1() { n1Play = !n1Play; document.getElementById('pNew1PlayBtn').textContent = n1Play ? 'Pause' : 'Play'; }
  function updateNew1() {
    const fs = parseInt(document.getElementById('pNew1Fs').value, 10), fN = fs / 2;
    const { fa } = calcAlias(1800, fs), aliased = 1800 > fN, almostExact = fs >= 14000;
    const dots = Math.floor(0.02 * fs) + 1;
    document.getElementById('pNew1Badge').textContent = `${fs.toLocaleString()} /sec`;
    if (aliased) {
      document.getElementById('pNew1EqMain').innerHTML = `<strong>${fs.toLocaleString()} photos/sec</strong> is TOO SLOW &rarr; <strong style="color:#b42332">Fake Slow Bumps Appear!</strong>`;
      document.getElementById('pNew1EqSub').textContent = `Each yellow dot catches a different peak or valley of the fast rattle, drawing fake slow bumps (~${fa} Hz)!`;
    } else if (!almostExact) {
      document.getElementById('pNew1EqMain').innerHTML = `<strong>${fs.toLocaleString()} photos/sec</strong> &rarr; <strong style="color:#894800">No Fake Slow Bumps, But Teeth Still Look Pointy!</strong>`;
      document.getElementById('pNew1EqSub').textContent = `Fast enough to avoid fake slow bumps, but slide higher (15,000–20,000 /sec) to make the curve smooth!`;
    } else {
      document.getElementById('pNew1EqMain').innerHTML = `<strong>${fs.toLocaleString()} photos/sec</strong> &rarr; <strong style="color:#00694e">Almost Identical to Real Sensor (Track 3)!</strong>`;
      document.getElementById('pNew1EqSub').textContent = `With ${dots} dots in 20 ms (~${(fs/1800).toFixed(1)} dots per rattle cycle), Track 4 hugs Track 3 almost perfectly!`;
    }
    document.getElementById('pNew1DynRate').innerHTML = `<strong>Track 4 — Computer Output (${fs.toLocaleString()} /sec):</strong> Captures <strong>${dots} yellow dots</strong> in 20 ms.`;
    document.getElementById('pNew1DynEffect').innerHTML = aliased
      ? `<strong>What Goes Wrong:</strong> Connecting sparse dots draws <span class="dsp_lesson__warning_term">fake slow bumps</span> that don't match Track 1 or Track 3!`
      : (almostExact ? `<strong>Almost Exact Match!</strong> Switch to <strong>Overlay 3+4</strong> to see Track 4 hug the real blue wave!` : `<strong>Getting Closer:</strong> No fake slow bumps—keep pressing <strong>+</strong> to see it match Track 3 almost identically!`);
    drawNew1();
  }
  function drawNew1() {
    const res = setupCanvas(document.getElementById('canvasNew1')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('pNew1Fs').value, 10);
    const { fa } = calcAlias(1800, fs), aliased = 1800 > fs / 2, almostExact = fs >= 14000;
    ctx.clearRect(0, 0, w, h);

    // Left Zone (25%): Physical Motor + Accelerometer
    const leftW = w * 0.25, mx = leftW * 0.45, my = h * 0.56;
    const dy = Math.sin(n1Time * 4.5) * 4.5 + Math.sin(n1Time * 42) * 2.2;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('Physical Motor + Sensor', 8, 16);
    ctx.fillStyle = '#b6cbe1'; ctx.fillRect(mx - 44, my + 34, 88, 7);
    ctx.fillStyle = '#dcecfb'; ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2;
    ctx.fillRect(mx - 34, my - 20 + dy, 68, 50); ctx.strokeRect(mx - 34, my - 20 + dy, 68, 50);
    ctx.strokeStyle = 'rgba(56,189,248,0.45)'; ctx.lineWidth = 1.5;
    for (let i = -12; i <= 18; i += 8) { ctx.beginPath(); ctx.moveTo(mx - 26, my + i + dy); ctx.lineTo(mx + 12, my + i + dy); ctx.stroke(); }
    const gx = mx + 42, gy = my + 4 + dy;
    ctx.fillStyle = '#516781'; ctx.fillRect(mx + 34, gy - 4, 8, 8);
    ctx.save(); ctx.translate(gx + 6, gy); ctx.rotate(n1Time * 16);
    ctx.fillStyle = '#b42332'; ctx.beginPath(); ctx.arc(0, 0, 10, 0, Math.PI * 2); ctx.fill();
    for (let t = 0; t < 8; t++) { ctx.rotate(Math.PI / 4); ctx.fillRect(-2, -14, 4, 5); }
    ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(0, 0, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.fillStyle = '#b42332'; ctx.font = 'bold 9.5px monospace'; ctx.fillText('1800 Hz', gx - 12, gy - 18);
    ctx.fillStyle = '#00694e'; ctx.fillText('100 Hz Hum', mx - 28, my + 54);
    ctx.fillStyle = '#894800'; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
    ctx.fillRect(mx - 14, my - 34 + dy, 28, 14); ctx.strokeRect(mx - 14, my - 34 + dy, 28, 14);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 8px sans-serif'; ctx.fillText('ACCEL', mx - 12, my - 24 + dy);

    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(leftW, 8); ctx.lineTo(leftW, h - 8); ctx.stroke(); ctx.setLineDash([]);

    // Right Zone (75%): Dynamic Selected Tracks OR Overlay 3+4
    const tx = leftW + 12, tw = w - tx - 12, Tview = 0.020, tShift = n1Time * 0.0025;
    const fHum = 100, fGear = 1800, Npts = 400;
    const padTop = 6, padBot = 14, gapY = 6;
    const nMax = Math.floor(Tview * fs);

    function sampleCombined(t) {
      return 0.62 * Math.cos(2 * Math.PI * fHum * (t + tShift)) + 0.38 * Math.cos(2 * Math.PI * fGear * (t + tShift));
    }

    function drawBox(y0, bh, title, titleColor, borderCol) {
      const mid = y0 + bh * 0.56;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = borderCol || '#e5effa'; ctx.lineWidth = 1.4;
      ctx.fillRect(tx, y0, tw, bh); ctx.strokeRect(tx, y0, tw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(tx + 4, mid); ctx.lineTo(tx + tw - 4, mid); ctx.stroke();
      ctx.fillStyle = titleColor; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText(title, tx + 8, y0 + 14);
      return { mid, amp: bh * 0.36 };
    }

    if (n1Overlay) {
      const bh = h - padTop - padBot;
      const lbl = aliased
        ? `COMBINED OVERLAY (3 + 4): Blue = True Sensor | Red/Yellow = Computer (${fs.toLocaleString()} /sec → Fake Slow Bumps!)`
        : `COMBINED OVERLAY (3 + 4): Blue = True Sensor | Green = Computer (${fs.toLocaleString()} /sec → ${almostExact ? 'Almost Identical!' : 'Close!'})`;
      const b = drawBox(padTop, bh, lbl, aliased ? '#b42332' : '#00694e', aliased ? '#b42332' : '#00694e');
      // True Track 3 (Blue)
      ctx.strokeStyle = 'rgba(56,189,248,0.85)'; ctx.lineWidth = 2.0; ctx.beginPath();
      for (let i = 0; i <= Npts; i++) {
        const t = (i / Npts) * Tview, px = tx + 6 + (i / Npts) * (tw - 12), py = b.mid - sampleCombined(t) * b.amp;
        i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
      // Sampled Track 4 (Red/Green + Yellow dots)
      ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = aliased ? 2.6 : 2.0; ctx.beginPath();
      const pts = [];
      for (let n = 0; n <= nMax; n++) {
        const t = n / fs, px = tx + 6 + (t / Tview) * (tw - 12), py = b.mid - sampleCombined(t) * b.amp;
        pts.push({ px, py }); n === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
      }
      ctx.stroke();
      const dotR = fs <= 2000 ? 4.2 : (fs <= 6000 ? 2.6 : 1.7);
      ctx.fillStyle = '#894800';
      pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dotR, 0, Math.PI * 2); ctx.fill(); });
    } else {
      const active = [0, 1, 2, 3].filter(i => n1Tracks[i]);
      const bh = (h - padTop - padBot - gapY * (active.length - 1)) / active.length;
      active.forEach((tr, slot) => {
        const y0 = padTop + slot * (bh + gapY);
        if (tr === 0) {
          const b = drawBox(y0, bh, '1. Motor Hum (100 Hz — Smooth Desired Motion)', '#00694e', '#e5effa');
          ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.3; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - Math.cos(2*Math.PI*fHum*(t+tShift))*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else if (tr === 1) {
          const b = drawBox(y0, bh, '2. Super-Fast Gear Rattle (1800 Hz — Unwanted Buzz)', '#b42332', '#e5effa');
          ctx.strokeStyle = '#b42332'; ctx.lineWidth = 1.6; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - Math.cos(2*Math.PI*fGear*(t+tShift))*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else if (tr === 2) {
          const b = drawBox(y0, bh, '3. Accelerometer Feels (1 + 2 Combined)', '#155ea5', '#e5effa');
          ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 1.7; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - sampleCombined(t)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else if (tr === 3) {
          const ttl = aliased ? `4. Computer Drawing (${fs.toLocaleString()} /sec): Too Few Dots → Fake Slow Bumps!` : `4. Computer Drawing (${fs.toLocaleString()} /sec): ${almostExact ? 'Almost Identical to Track 3!' : 'No Fake Slow Bumps!'}`;
          const b = drawBox(y0, bh, ttl, aliased ? '#b42332' : '#00694e', aliased ? '#b42332' : '#00694e');
          ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = aliased ? 2.3 : 1.7; ctx.beginPath();
          const pts = [];
          for (let n = 0; n <= nMax; n++) { const t = n/fs, px = tx+6+(t/Tview)*(tw-12), py = b.mid - sampleCombined(t)*b.amp; pts.push({px,py}); n===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
          const dotR = fs <= 2000 ? 3.5 : (fs <= 6000 ? 2.2 : 1.4);
          ctx.fillStyle = '#894800'; pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dotR, 0, Math.PI * 2); ctx.fill(); });
        }
      });
    }
    ctx.fillStyle = '#516781'; ctx.font = '9.5px monospace';
    ctx.fillText('0 ms', tx + 4, h - 2); ctx.fillText('10 ms', tx + tw / 2 - 14, h - 2); ctx.fillText('20 ms', tx + tw - 32, h - 2);
    document.getElementById('pNew1Caption').innerHTML = `<span>Rate: ${fs.toLocaleString()} /sec | Dots: ${nMax + 1}</span><span>${aliased ? 'Too slow → Fake slow bumps!' : (almostExact ? 'Almost identical to Track 3 ✓' : 'No fake bumps — increase rate to smooth!')}</span>`;
  }

  // ==================== NEW SLIDE 5 (index 4): AUDIO & ACOUSTIC CAPTURE (2-TRACK + OVERLAY) ====================
  let n2Play = true, n2Time = 0;
  let n2Tracks = [true, true], n2Overlay = false;

  function syncN2Buttons() {
    document.getElementById('n2Tb0').className = (!n2Overlay && n2Tracks[0]) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n2Tb1').className = (!n2Overlay && n2Tracks[1]) ? 'signal_tracks__toggle signal_tracks__toggle--output' : 'signal_tracks__toggle';
    document.getElementById('n2TbAll').className = (!n2Overlay && n2Tracks[0] && n2Tracks[1]) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n2TbOv').className = n2Overlay ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
  }
  function toggleN2Track(i) {
    if (n2Overlay) { n2Overlay = false; n2Tracks = [false, false]; n2Tracks[i] = true; }
    else { n2Tracks[i] = !n2Tracks[i]; if (!n2Tracks.some(Boolean)) n2Tracks[i] = true; }
    syncN2Buttons(); drawNew2();
  }
  function setN2Preset(m) {
    if (m === 'overlay') n2Overlay = true;
    else { n2Overlay = false; n2Tracks = [true, true]; }
    syncN2Buttons(); drawNew2();
  }
  function toggleNew2() { n2Play = !n2Play; document.getElementById('pNew2PlayBtn').textContent = n2Play ? 'Pause' : 'Play'; }
  function updateNew2() {
    const fs = parseInt(document.getElementById('pNew2Fs').value, 10), fTrue = 3500;
    const { fa } = calcAlias(fTrue, fs), aliased = fTrue > fs / 2, almostExact = fs >= 28000;
    document.getElementById('pNew2Badge').textContent = `${fs.toLocaleString()} /sec`;
    if (aliased) {
      document.getElementById('pNew2EqMain').innerHTML = `3500 Hz Whistle at <strong>${fs.toLocaleString()} /sec</strong> &rarr; <strong style="color:#b42332">Plays Back as Fake Low Rumble!</strong>`;
      document.getElementById('pNew2EqSub').textContent = `Blinking too slowly makes the tight 3500 Hz air waves play back as a deep, fake ~${fa} Hz hum!`;
    } else if (!almostExact) {
      document.getElementById('pNew2EqMain').innerHTML = `3500 Hz Whistle at <strong>${fs.toLocaleString()} /sec</strong> &rarr; <strong style="color:#894800">True Pitch, Slightly Jagged!</strong>`;
      document.getElementById('pNew2EqSub').textContent = `No fake rumble! Slide up toward 30,000–40,000 /sec (near CD quality) for an almost exact curve match!`;
    } else {
      document.getElementById('pNew2EqMain').innerHTML = `3500 Hz Whistle at <strong>${fs.toLocaleString()} /sec</strong> &rarr; <strong style="color:#00694e">Almost Identical to True Whistle!</strong>`;
      document.getElementById('pNew2EqSub').textContent = `With ~${(fs/3500).toFixed(1)} snapshots per sound cycle, the recorded wave hugs the true air pressure wave!`;
    }
    document.getElementById('pNew2DynClock').innerHTML = `<strong>Recorder Rate (${fs.toLocaleString()} /sec):</strong> ${aliased ? 'Too slow for the 3500 Hz whistle!' : (almostExact ? 'Near studio quality — captures smooth waveform!' : 'Fast enough to prevent fake rumble!')}`;
    document.getElementById('pNew2DynSound').innerHTML = aliased
      ? `<strong>Playback Result:</strong> A <span class="dsp_lesson__warning_term">fake deep rumble</span> that never existed in the room!`
      : `<strong>Playback Result:</strong> The <span class="dsp_lesson__result">true high-pitched 3500 Hz whistle</span>!`;
    drawNew2();
  }
  function drawNew2() {
    const res = setupCanvas(document.getElementById('canvasNew2')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('pNew2Fs').value, 10), fTrue = 3500;
    const { fa } = calcAlias(fTrue, fs), aliased = fTrue > fs / 2, almostExact = fs >= 28000;
    ctx.clearRect(0, 0, w, h);

    // Left Zone (34%): Animated Speaker + Pressure Arcs + Mic
    const leftW = w * 0.34, midY = h * 0.54, spkX = 42, micX = leftW - 34;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('Air Waves (3500 Hz) → Mic', 10, 16);
    ctx.fillStyle = '#b6cbe1'; ctx.fillRect(14, midY - 14, 14, 28);
    ctx.fillStyle = '#155ea5'; ctx.beginPath(); ctx.moveTo(28, midY - 12); ctx.lineTo(spkX, midY - 24); ctx.lineTo(spkX, midY + 24); ctx.lineTo(28, midY + 12); ctx.closePath(); ctx.fill();
    const maxR = Math.max(24, micX - spkX - 10);
    for (let i = 0; i < 8; i++) {
      const r = ((n2Time * 80 + i * (maxR / 8)) % maxR) + 8;
      ctx.strokeStyle = `rgba(56,189,248,${Math.max(0.12, 1 - r / maxR)})`; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(spkX, midY, r, -0.55, 0.55); ctx.stroke();
    }
    const vib = Math.sin(n2Time * 40) * 2.5;
    ctx.fillStyle = '#7994ae'; ctx.fillRect(micX, midY - 8, 22, 16);
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(micX + vib, midY, 12, Math.PI * 0.5, Math.PI * 1.5); ctx.fill();
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(leftW, 8); ctx.lineTo(leftW, h - 8); ctx.stroke(); ctx.setLineDash([]);

    // Right Zone (66%): 2 ms Audio Window (7 cycles of 3500 Hz)
    const tx = leftW + 12, tw = w - tx - 12, Tview = 0.002, tShift = n2Time * 0.00025;
    const padTop = 8, padBot = 14, gapY = 8, Npts = 320, nMax = Math.floor(Tview * fs);
    function audioVal(t) { return Math.cos(2 * Math.PI * fTrue * (t + tShift)); }

    function drawBox(y0, bh, title, tCol, bCol) {
      const mid = y0 + bh * 0.56;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = bCol || '#e5effa'; ctx.lineWidth = 1.4;
      ctx.fillRect(tx, y0, tw, bh); ctx.strokeRect(tx, y0, tw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(tx + 4, mid); ctx.lineTo(tx + tw - 4, mid); ctx.stroke();
      ctx.fillStyle = tCol; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText(title, tx + 8, y0 + 14);
      return { mid, amp: bh * 0.35 };
    }

    if (n2Overlay) {
      const bh = h - padTop - padBot;
      const b = drawBox(padTop, bh, `OVERLAY (1 + 2): Blue = True 3500 Hz | ${aliased ? 'Red = Fake ' + fa + ' Hz Rumble!' : 'Green = Captured Audio'}`, aliased ? '#b42332' : '#00694e', aliased ? '#b42332' : '#00694e');
      ctx.strokeStyle = 'rgba(56,189,248,0.8)'; ctx.lineWidth = 2; ctx.beginPath();
      for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - audioVal(t)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = aliased ? 2.6 : 2.0; ctx.beginPath();
      const pts = [];
      for (let n = 0; n <= nMax; n++) { const t = n/fs, px = tx+6+(t/Tview)*(tw-12), py = b.mid - audioVal(t)*b.amp; pts.push({px,py}); n===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      const dr = fs <= 8000 ? 4.2 : (fs <= 20000 ? 2.6 : 1.8);
      ctx.fillStyle = '#894800'; pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
    } else {
      const active = [0, 1].filter(i => n2Tracks[i]);
      const bh = (h - padTop - padBot - gapY * (active.length - 1)) / active.length;
      active.forEach((tr, slot) => {
        const y0 = padTop + slot * (bh + gapY);
        if (tr === 0) {
          const b = drawBox(y0, bh, '1. True Air-Pressure Wave at Mic (3500 Hz Whistle)', '#155ea5', '#e5effa');
          ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.1; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - audioVal(t)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else {
          const ttl = aliased ? `2. Recorded Output (${fs.toLocaleString()} /sec): Fake ~${fa} Hz Rumble!` : `2. Recorded Output (${fs.toLocaleString()} /sec): ${almostExact ? 'Almost Identical!' : 'True 3500 Hz Pitch!'}`;
          const b = drawBox(y0, bh, ttl, aliased ? '#b42332' : '#00694e', aliased ? '#b42332' : '#00694e');
          ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = aliased ? 2.5 : 1.9; ctx.beginPath();
          const pts = [];
          for (let n = 0; n <= nMax; n++) { const t = n/fs, px = tx+6+(t/Tview)*(tw-12), py = b.mid - audioVal(t)*b.amp; pts.push({px,py}); n===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
          const dr = fs <= 8000 ? 4.0 : (fs <= 20000 ? 2.4 : 1.6);
          ctx.fillStyle = '#894800'; pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
        }
      });
    }
    ctx.fillStyle = '#516781'; ctx.font = '9.5px monospace';
    ctx.fillText('0 ms', tx + 4, h - 2); ctx.fillText('1 ms', tx + tw / 2 - 12, h - 2); ctx.fillText('2 ms', tx + tw - 28, h - 2);
    document.getElementById('pNew2Caption').innerHTML = `<span>Recorder: ${fs.toLocaleString()} /sec | Dots in 2 ms: ${nMax + 1}</span><span>${aliased ? 'Fake Low Rumble (~' + fa + ' Hz)!' : (almostExact ? 'Almost identical to 3500 Hz ✓' : 'No fake rumble — slide higher to smooth!')}</span>`;
  }

  // ==================== NEW SLIDE 6 (index 5): SOLAR PV INVERTER RIPPLE (4-TRACK + OVERLAY) ====================
  let n3Play = true, n3Time = 0;
  let n3Tracks = [true, true, true, true], n3Overlay = false;

  function syncN3Buttons() {
    const cls = ['signal_tracks__toggle--input', 'signal_tracks__toggle--interference', 'signal_tracks__toggle--selected', 'signal_tracks__toggle--output'];
    for (let i = 0; i < 4; i++) document.getElementById('n3Tb' + i).className = (!n3Overlay && n3Tracks[i]) ? ('signal_tracks__toggle ' + cls[i]) : 'signal_tracks__toggle';
    document.getElementById('n3TbAll').className = (!n3Overlay && n3Tracks.every(Boolean)) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n3TbOv').className = n3Overlay ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
  }
  function toggleN3Track(i) {
    if (n3Overlay) { n3Overlay = false; n3Tracks = [false, false, false, false]; n3Tracks[i] = true; }
    else { n3Tracks[i] = !n3Tracks[i]; if (!n3Tracks.some(Boolean)) n3Tracks[i] = true; }
    syncN3Buttons(); drawNew3();
  }
  function setN3Preset(m) {
    if (m === 'overlay') n3Overlay = true;
    else { n3Overlay = false; n3Tracks = [true, true, true, true]; }
    syncN3Buttons(); drawNew3();
  }
  function toggleNew3() { n3Play = !n3Play; document.getElementById('pNew3PlayBtn').textContent = n3Play ? 'Pause' : 'Play'; }
  function updateNew3() {
    const pts = parseInt(document.getElementById('pNew3Pts').value, 10);
    const isSlow = pts <= 20, isExact = pts >= 140;
    document.getElementById('pNew3Badge').textContent = `${pts} dots`;
    if (isSlow) {
      document.getElementById('pNew3EqMain').innerHTML = `Slow Logger (${pts} dots): Sees <strong style="color:#894800">Cloud Drift Only</strong> — <strong style="color:#b42332">Fast Ripple Missed!</strong>`;
      document.getElementById('pNew3EqSub').textContent = `Too few snapshots to see the fast inverter switching teeth—zero harmonic inference possible!`;
    } else if (!isExact) {
      document.getElementById('pNew3EqMain').innerHTML = `Medium Rate (${pts} dots): <strong style="color:#894800">Partial Ripple Visible (Still Jagged!)</strong>`;
      document.getElementById('pNew3EqSub').textContent = `Keep pressing + toward 150–185 dots to resolve every switching peak cleanly!`;
    } else {
      document.getElementById('pNew3EqMain').innerHTML = `High-Rate Isolated Digitizer (${pts} dots): <strong style="color:#00694e">Almost Identical to True PV Bus!</strong>`;
      document.getElementById('pNew3EqSub').textContent = `Dense snapshots capture BOTH the slow cloud drift and every fast switching ripple peak!`;
    }
    document.getElementById('pNew3DynMode').innerHTML = `<strong>Track 4 — Logger (${pts} dots):</strong> ${isSlow ? 'Coarse energy logger misses the switching ripple.' : (isExact ? 'High-rate digitizer matches Track 3 almost identically!' : 'Starting to capture the switching ripple—slide higher!')}`;
    document.getElementById('pNew3DynLimit').innerHTML = isSlow
      ? `<strong>Engineering Limit:</strong> Cannot inspect switching harmonics from slow logger data!`
      : `<strong>Decision Supported:</strong> Power engineers can now see true inverter ripple (V)!`;
    drawNew3();
  }
  function drawNew3() {
    const res = setupCanvas(document.getElementById('canvasNew3')); if (!res) return;
    const { ctx, w, h } = res, pts = parseInt(document.getElementById('pNew3Pts').value, 10);
    const isSlow = pts <= 20, isExact = pts >= 140;
    ctx.clearRect(0, 0, w, h);

    // Left Zone (26%): Sun + Cloud + PV Panel + Inverter
    const leftW = w * 0.26, sy = h * 0.62;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('Solar PV + Inverter', 10, 16);
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(38, 46, 13, 0, Math.PI * 2); ctx.fill();
    const cx = 42 + Math.sin(n3Time * 1.4) * 20;
    ctx.fillStyle = 'rgba(203,213,225,0.85)';
    ctx.beginPath(); ctx.arc(cx, 54, 9, 0, Math.PI * 2); ctx.arc(cx + 10, 52, 11, 0, Math.PI * 2); ctx.arc(cx + 20, 55, 8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#dcecfb'; ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 1.8;
    ctx.fillRect(14, sy - 14, 58, 38); ctx.strokeRect(14, sy - 14, 58, 38);
    ctx.strokeStyle = 'rgba(56,189,248,0.4)'; ctx.lineWidth = 1;
    for (let x = 28; x < 72; x += 14) { ctx.beginPath(); ctx.moveTo(x, sy - 14); ctx.lineTo(x, sy + 24); ctx.stroke(); }
    ctx.fillStyle = '#f5f9fe'; ctx.strokeStyle = '#894800'; ctx.lineWidth = 1.8;
    ctx.fillRect(82, sy - 8, 48, 30); ctx.strokeRect(82, sy - 8, 48, 30);
    ctx.fillStyle = '#12304f'; ctx.font = 'bold 8.5px sans-serif'; ctx.fillText('INVERTER', 85, sy + 5);
    ctx.fillStyle = Math.sin(n3Time * 35) > 0 ? '#00694e' : '#b42332';
    ctx.beginPath(); ctx.arc(106, sy + 14, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(leftW, 8); ctx.lineTo(leftW, h - 8); ctx.stroke(); ctx.setLineDash([]);

    // Right Zone (74%): 4 Tracks or Overlay 3+4
    const tx = leftW + 12, tw = w - tx - 12, padTop = 6, padBot = 10, gapY = 6, Npts = 320;
    function pvCloud(r) { return Math.sin(r * Math.PI * 2 - n3Time * 1.1); }
    function pvRip(r) { return Math.sin(r * Math.PI * 36 - n3Time * 16); }
    function pvBus(r) { return 0.62 * pvCloud(r) + 0.38 * pvRip(r); }

    function drawBox(y0, bh, title, tCol, bCol) {
      const mid = y0 + bh * 0.56;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = bCol || '#e5effa'; ctx.lineWidth = 1.4;
      ctx.fillRect(tx, y0, tw, bh); ctx.strokeRect(tx, y0, tw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(tx + 4, mid); ctx.lineTo(tx + tw - 4, mid); ctx.stroke();
      ctx.fillStyle = tCol; ctx.font = 'bold 10px sans-serif'; ctx.fillText(title, tx + 7, y0 + 13);
      return { mid, amp: bh * 0.35 };
    }

    if (n3Overlay) {
      const bh = h - padTop - padBot;
      const b = drawBox(padTop, bh, `OVERLAY (3 + 4): Blue = True PV Bus | ${isSlow ? 'Red = Slow Logger (Misses Ripple!)' : 'Green = Digitizer (' + pts + ' dots)'}`, isSlow ? '#b42332' : '#00694e', isSlow ? '#b42332' : '#00694e');
      ctx.strokeStyle = 'rgba(56,189,248,0.85)'; ctx.lineWidth = 1.9; ctx.beginPath();
      for (let i = 0; i <= Npts; i++) { const r = i/Npts, px = tx+6+r*(tw-12), py = b.mid - pvBus(r)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      ctx.strokeStyle = isSlow ? '#b42332' : '#00694e'; ctx.lineWidth = isSlow ? 2.6 : 1.9; ctx.beginPath();
      const dPts = [];
      for (let i = 0; i <= pts; i++) { const r = i/pts, px = tx+6+r*(tw-12), py = b.mid - pvBus(r)*b.amp; dPts.push({px,py}); i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      const dr = pts <= 25 ? 4.2 : (pts <= 80 ? 2.4 : 1.5);
      ctx.fillStyle = '#894800'; dPts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
    } else {
      const active = [0, 1, 2, 3].filter(i => n3Tracks[i]);
      const bh = (h - padTop - padBot - gapY * (active.length - 1)) / active.length;
      active.forEach((tr, slot) => {
        const y0 = padTop + slot * (bh + gapY);
        if (tr === 0) {
          const b = drawBox(y0, bh, '1. Slow Cloud Drift (DC Energy Trend)', '#00694e', '#e5effa');
          ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.2; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const r = i/Npts, px = tx+6+r*(tw-12), py = b.mid - pvCloud(r)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else if (tr === 1) {
          const b = drawBox(y0, bh, '2. Rapid Inverter Switching Ripple (High-Frequency V)', '#b42332', '#e5effa');
          ctx.strokeStyle = '#b42332'; ctx.lineWidth = 1.5; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const r = i/Npts, px = tx+6+r*(tw-12), py = b.mid - pvRip(r)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else if (tr === 2) {
          const b = drawBox(y0, bh, '3. True PV Bus Voltage (1 + 2 Combined)', '#155ea5', '#e5effa');
          ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 1.6; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const r = i/Npts, px = tx+6+r*(tw-12), py = b.mid - pvBus(r)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else {
          const ttl = isSlow ? `4. Logger Output (${pts} dots): Ripple Missed!` : `4. Digitizer Output (${pts} dots): ${isExact ? 'Almost Identical to Track 3!' : 'Partial Ripple'}`;
          const b = drawBox(y0, bh, ttl, isSlow ? '#b42332' : '#00694e', isSlow ? '#b42332' : '#00694e');
          ctx.strokeStyle = isSlow ? '#b42332' : '#00694e'; ctx.lineWidth = isSlow ? 2.4 : 1.7; ctx.beginPath();
          const dPts = [];
          for (let i = 0; i <= pts; i++) { const r = i/pts, px = tx+6+r*(tw-12), py = b.mid - pvBus(r)*b.amp; dPts.push({px,py}); i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
          const dr = pts <= 25 ? 3.8 : (pts <= 80 ? 2.2 : 1.4);
          ctx.fillStyle = '#894800'; dPts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
        }
      });
    }
    document.getElementById('pNew3Caption').innerHTML = `<span>Samples in Window: ${pts} dots</span><span>${isSlow ? 'Slow logger misses fast switching ripple!' : (isExact ? 'Almost identical to True PV Bus ✓' : 'Slide higher to match switching peaks!')}</span>`;
  }

  // ==================== NEW SLIDE 7 (index 6): SPINNING WHEEL & MCU TIMER (2-TRACK + OVERLAY) ====================
  let n4Play = true, n4RealAng = 0, n4SnapAng = 0, n4FrameAccum = 0, n4Time = 0;
  let n4Tracks = [true, true], n4Overlay = false;

  function syncN4Buttons() {
    document.getElementById('n4Tb0').className = (!n4Overlay && n4Tracks[0]) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n4Tb1').className = (!n4Overlay && n4Tracks[1]) ? 'signal_tracks__toggle signal_tracks__toggle--output' : 'signal_tracks__toggle';
    document.getElementById('n4TbAll').className = (!n4Overlay && n4Tracks[0] && n4Tracks[1]) ? 'signal_tracks__toggle signal_tracks__toggle--selected' : 'signal_tracks__toggle';
    document.getElementById('n4TbOv').className = n4Overlay ? 'signal_tracks__toggle signal_tracks__toggle--overlay' : 'signal_tracks__toggle';
  }
  function toggleN4Track(i) {
    if (n4Overlay) { n4Overlay = false; n4Tracks = [false, false]; n4Tracks[i] = true; }
    else { n4Tracks[i] = !n4Tracks[i]; if (!n4Tracks.some(Boolean)) n4Tracks[i] = true; }
    syncN4Buttons(); drawNew4();
  }
  function setN4Preset(m) {
    if (m === 'overlay') n4Overlay = true;
    else { n4Overlay = false; n4Tracks = [true, true]; }
    syncN4Buttons(); drawNew4();
  }
  function toggleNew4() { n4Play = !n4Play; document.getElementById('pNew4PlayBtn').textContent = n4Play ? 'Pause' : 'Play'; }
  function updateNew4() {
    const rps = parseInt(document.getElementById('pNew4Rps').value, 10);
    const fs = parseInt(document.getElementById('pNew4Fs').value, 10);
    const k = Math.round(rps / fs), appSigned = rps - k * fs;
    const almostExact = fs >= rps * 8;
    document.getElementById('pNew4Badge').textContent = `${rps} rev/s`;
    document.getElementById('pNew4FsBadge').textContent = `${fs} /sec`;
    let status = '';
    if (appSigned === 0) status = `<strong style="color:#894800">APPEARS FROZEN! (0 rev/s)</strong>`;
    else if (appSigned < 0) status = `<strong style="color:#b42332">SPINS BACKWARDS (${Math.abs(appSigned)} rev/s)!</strong>`;
    else if (almostExact) status = `<strong style="color:#00694e">Spins Forward (+${appSigned} rev/s — Almost Identical!)</strong>`;
    else status = `<strong style="color:#00694e">Spins Forward (+${appSigned} rev/s)</strong>`;
    document.getElementById('pNew4EqMain').innerHTML = `Real: <strong>+${rps} rev/s</strong> &nbsp;|&nbsp; Clock (${fs} /sec): ${status}`;
    document.getElementById('pNew4EqSub').textContent = appSigned < 0
      ? `Clock (${fs} /sec) is too slow—each snapshot catches the red dot slightly behind where it was!`
      : (almostExact ? `Clock (${fs} /sec) is ${(fs/rps).toFixed(1)}× faster than wheel—sampled wheel matches real wheel smoothly!` : `Clock (${fs} /sec) captures the true forward direction; raise it higher to smooth the curve!`);
    document.getElementById('pNew4DynSpin').innerHTML = `<strong>Wheel (${rps} rev/s) vs. Clock (${fs} /sec):</strong> ${rps > fs/2 ? 'Clock is TOO SLOW!' : (almostExact ? 'Clock is super fast — almost exact match!' : 'Fast enough to see true forward spin!')}`;
    document.getElementById('pNew4DynLook').innerHTML = appSigned < 0
      ? `<strong>Wagon-Wheel Illusion!</strong> Wheel looks like it spins <strong>backwards</strong>—raise the Clock slider to fix it!`
      : (appSigned === 0 ? `<strong>Frozen Still!</strong> Every snapshot catches the red dot at the exact same angle!` : `<strong>Honest Spin:</strong> Forward clockwise direction preserved!`);
    drawNew4();
  }
  function drawWheelMini(ctx, cx, cy, R, ang, label, subColor) {
    ctx.save();
    ctx.strokeStyle = '#7994ae'; ctx.lineWidth = 7; ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = subColor; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, cy, R - 3, 0, Math.PI * 2); ctx.stroke();
    ctx.translate(cx, cy); ctx.rotate(ang);
    for (let i = 0; i < 6; i++) {
      ctx.strokeStyle = i === 0 ? '#b42332' : '#415975'; ctx.lineWidth = i === 0 ? 3.2 : 1.6;
      ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0, -(R - 4)); ctx.stroke();
      ctx.rotate(Math.PI / 3);
    }
    ctx.fillStyle = '#b42332'; ctx.beginPath(); ctx.arc(0, -(R - 10), 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#f5f9fe'; ctx.beginPath(); ctx.arc(0, 0, 6, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    ctx.fillStyle = subColor; ctx.font = 'bold 10px sans-serif'; ctx.fillText(label, cx - R - 10, cy + R + 15);
  }
  function drawNew4() {
    const res = setupCanvas(document.getElementById('canvasNew4')); if (!res) return;
    const { ctx, w, h } = res, rps = parseInt(document.getElementById('pNew4Rps').value, 10), fs = parseInt(document.getElementById('pNew4Fs').value, 10);
    const appSigned = rps - Math.round(rps / fs) * fs, aliased = appSigned <= 0, almostExact = fs >= rps * 8;
    ctx.clearRect(0, 0, w, h);

    // Left Zone (32%): Stacked Real Wheel (top) + Sampled Wheel (bottom)
    const leftW = w * 0.32, R = Math.min(leftW * 0.28, h * 0.17);
    const rightCol = appSigned < 0 ? '#b42332' : (appSigned === 0 ? '#894800' : '#00694e');
    drawWheelMini(ctx, leftW * 0.5, h * 0.26, R, n4RealAng, `REAL (+${rps} rev/s)`, '#155ea5');
    drawWheelMini(ctx, leftW * 0.5, h * 0.74, R, n4SnapAng, appSigned < 0 ? `MCU (${appSigned} BACK!)` : (appSigned === 0 ? 'MCU (FROZEN!)' : `MCU (+${appSigned} CW)`), rightCol);

    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(leftW, 8); ctx.lineTo(leftW, h - 8); ctx.stroke(); ctx.setLineDash([]);

    // Right Zone (68%): Spoke Height Time-Series (0.25 s window)
    const tx = leftW + 12, tw = w - tx - 12, Tview = 0.25, tShift = n4Time * 0.08;
    const padTop = 8, padBot = 14, gapY = 8, Npts = 260, nMax = Math.floor(Tview * fs);
    function spokeY(t) { return Math.cos(2 * Math.PI * rps * (t + tShift)); }

    function drawBox(y0, bh, title, tCol, bCol) {
      const mid = y0 + bh * 0.56;
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = bCol || '#e5effa'; ctx.lineWidth = 1.4;
      ctx.fillRect(tx, y0, tw, bh); ctx.strokeRect(tx, y0, tw, bh);
      ctx.strokeStyle = '#f5f9fe'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(tx + 4, mid); ctx.lineTo(tx + tw - 4, mid); ctx.stroke();
      ctx.fillStyle = tCol; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText(title, tx + 8, y0 + 14);
      return { mid, amp: bh * 0.35 };
    }

    if (n4Overlay) {
      const bh = h - padTop - padBot;
      const b = drawBox(padTop, bh, `OVERLAY (1 + 2): Blue = Real Red Spoke | ${aliased ? 'Red = Illusion!' : 'Green = MCU Clock (' + fs + ' /sec)'}`, rightCol, rightCol);
      ctx.strokeStyle = 'rgba(56,189,248,0.8)'; ctx.lineWidth = 2; ctx.beginPath();
      for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - spokeY(t)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      ctx.strokeStyle = rightCol; ctx.lineWidth = aliased ? 2.6 : 1.9; ctx.beginPath();
      const pts = [];
      for (let n = 0; n <= nMax; n++) { const t = n/fs, px = tx+6+(t/Tview)*(tw-12), py = b.mid - spokeY(t)*b.amp; pts.push({px,py}); n===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
      ctx.stroke();
      const dr = fs <= 48 ? 4.2 : (fs <= 120 ? 2.5 : 1.7);
      ctx.fillStyle = '#894800'; pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
    } else {
      const active = [0, 1].filter(i => n4Tracks[i]);
      const bh = (h - padTop - padBot - gapY * (active.length - 1)) / active.length;
      active.forEach((tr, slot) => {
        const y0 = padTop + slot * (bh + gapY);
        if (tr === 0) {
          const b = drawBox(y0, bh, `1. Real Red Spoke Height (+${rps} rev/s Clockwise)`, '#155ea5', '#e5effa');
          ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.1; ctx.beginPath();
          for (let i = 0; i <= Npts; i++) { const t = (i/Npts)*Tview, px = tx+6+(i/Npts)*(tw-12), py = b.mid - spokeY(t)*b.amp; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
        } else {
          const ttl = appSigned < 0 ? `2. Sampled MCU (${fs} /sec): Fake Slow Backward Wave!` : (appSigned === 0 ? `2. Sampled MCU (${fs} /sec): Flat Frozen Line!` : `2. Sampled MCU (${fs} /sec): ${almostExact ? 'Almost Identical!' : 'True Forward Spin'}`);
          const b = drawBox(y0, bh, ttl, rightCol, rightCol);
          ctx.strokeStyle = rightCol; ctx.lineWidth = aliased ? 2.5 : 1.8; ctx.beginPath();
          const pts = [];
          for (let n = 0; n <= nMax; n++) { const t = n/fs, px = tx+6+(t/Tview)*(tw-12), py = b.mid - spokeY(t)*b.amp; pts.push({px,py}); n===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }
          ctx.stroke();
          const dr = fs <= 48 ? 4.0 : (fs <= 120 ? 2.4 : 1.6);
          ctx.fillStyle = '#894800'; pts.forEach(p => { ctx.beginPath(); ctx.arc(p.px, p.py, dr, 0, Math.PI * 2); ctx.fill(); });
        }
      });
    }
    ctx.fillStyle = '#516781'; ctx.font = '9.5px monospace';
    ctx.fillText('0 s', tx + 4, h - 2); ctx.fillText('0.125 s', tx + tw / 2 - 18, h - 2); ctx.fillText('0.25 s', tx + tw - 32, h - 2);
    document.getElementById('pNew4Caption').innerHTML = `<span>Clock: ${fs} /sec | Wheel: ${rps} rev/s</span><span>${appSigned < 0 ? 'ILLUSION: Spins Backwards!' : (appSigned === 0 ? 'ILLUSION: Frozen!' : (almostExact ? 'Almost identical match ✓' : 'True Forward Spin ✓'))}</span>`;
  }

  // ==================== FREQUENCY f & PERIOD T ====================
  function updateP5() {
    const f = parseInt(document.getElementById('p5F').value, 10), Tms = (1000 / f).toFixed(2);
    document.getElementById('p5Badge').textContent = `f = ${f} Hz`;
    document.getElementById('p5EqMain').innerHTML = `T = <span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${f} Hz</span></span> = ${(1 / f).toFixed(4)} s = <strong style="color:#894800">${Tms} ms</strong>`;
    document.getElementById('p5EqSub').textContent = `In 1 second, the wave completes ${f} full cycles.`;
    document.getElementById('p5DynCalc').innerHTML = `<strong>Right now (f = ${f} Hz):</strong> 1 full cycle takes <strong>${Tms} ms</strong>.`;
    document.getElementById('p5DynEffect').innerHTML = `<strong>Visual Effect:</strong> Higher frequency packs more waves into the same 40 ms window!`;
    drawP5();
  }
  function drawP5() {
    const res = setupCanvas(document.getElementById('canvasP5')); if (!res) return;
    const { ctx, w, h } = res, f = parseInt(document.getElementById('p5F').value, 10);
    ctx.clearRect(0, 0, w, h);
    const Tview = 0.04, padX = 24, midY = h * 0.54, amp = h * 0.32, plotW = w - padX * 2;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('40 ms Time Window — Yellow Bracket Marks 1 Period T', 14, 18);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i <= 240; i++) {
      const t = (i / 240) * Tview, x = padX + (i / 240) * plotW, y = midY - Math.cos(2 * Math.PI * f * t) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    const xT = padX + Math.min(1, (1 / f) / Tview) * plotW;
    ctx.strokeStyle = '#894800'; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(padX, midY - amp - 12); ctx.lineTo(xT, midY - amp - 12); ctx.stroke();
    ctx.fillStyle = '#894800'; ctx.font = 'bold 11px monospace'; ctx.fillText(`T = ${(1000/f).toFixed(1)} ms`, padX + 4, midY - amp - 17);
    document.getElementById('p5Caption').innerHTML = `<span>f = ${f} Hz</span><span>T = ${(1000/f).toFixed(2)} ms</span>`;
  }

  // ==================== fs & Ts ====================
  function updateP6() {
    const fs = parseInt(document.getElementById('p6Fs').value, 10), Tms = (1000 / fs).toFixed(2);
    document.getElementById('p6Badge').textContent = `fs = ${fs} Hz`;
    document.getElementById('p6EqMain').innerHTML = `T<sub>s</sub> = <span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${fs} Hz</span></span> = <strong style="color:#894800">${Tms} ms</strong> &nbsp;|&nbsp; t<sub>n</sub> = n &middot; ${Tms} ms`;
    document.getElementById('p6EqSub').textContent = `ADC snaps ${fs} photos every second (gap = ${Tms} ms between dots).`;
    document.getElementById('p6DynCalc').innerHTML = `<strong>Right now (f<sub>s</sub> = ${fs} Hz):</strong> Dots are spaced every <strong>${Tms} ms</strong>.`;
    document.getElementById('p6DynEffect').innerHTML = `<strong>Effect:</strong> Doubling f<sub>s</sub> cuts the gap T<sub>s</sub> in half, packing twice as many dots onto the 50 Hz wave!`;
    drawP6();
  }
  function drawP6() {
    const res = setupCanvas(document.getElementById('canvasP6')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('p6Fs').value, 10);
    ctx.clearRect(0, 0, w, h);
    const Tview = 0.04, padX = 24, midY = h * 0.56, amp = h * 0.30, plotW = w - padX * 2;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = 'rgba(56,189,248,0.45)'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const t = (i / 200) * Tview, x = padX + (i / 200) * plotW, y = midY - Math.sin(2 * Math.PI * 50 * t) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    const nMax = Math.floor(Tview * fs);
    for (let n = 0; n <= nMax; n++) {
      const t = n / fs, x = padX + (t / Tview) * plotW, y = midY - Math.sin(2 * Math.PI * 50 * t) * amp;
      ctx.strokeStyle = '#00694e'; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x, midY); ctx.lineTo(x, y); ctx.stroke();
      ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p6Caption').innerHTML = `<span>fs = ${fs} Hz → Ts = ${(1000/fs).toFixed(2)} ms</span><span>Dots in 40 ms: ${nMax + 1}</span>`;
  }

  // ==================== SAMPLE COUNT N = fs * D ====================
  function updateP7() {
    const fs = parseInt(document.getElementById('p7Fs').value, 10), D = parseInt(document.getElementById('p7D').value, 10);
    const N = fs * D;
    document.getElementById('p7FsTxt').textContent = `${fs} Hz`;
    document.getElementById('p7DTxt').textContent = `${D} s`;
    document.getElementById('p7Badge').textContent = `N = ${N}`;
    document.getElementById('p7EqMain').innerHTML = `N = ${fs} samples/s &times; ${D} s = <strong style="color:#00694e">${N.toLocaleString()} samples</strong>`;
    document.getElementById('p7EqSub').textContent = `Array indices run from n = 0 up to n = ${N - 1}.`;
    document.getElementById('p7DynCalc').innerHTML = `<strong>Current Record:</strong> ${fs} Hz for ${D} s fills <strong>${N.toLocaleString()}</strong> memory slots (~${(N * 2 / 1024).toFixed(1)} KB at 16-bit).`;
    document.getElementById('p7DynEffect').innerHTML = `<strong>Memory Budget:</strong> Increasing either f<sub>s</sub> or D grows your stored array linearly.`;
    drawP7();
  }
  function drawP7() {
    const res = setupCanvas(document.getElementById('canvasP7')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('p7Fs').value, 10), D = parseInt(document.getElementById('p7D').value, 10), N = fs * D;
    ctx.clearRect(0, 0, w, h);
    const maxN = 10000, padL = 40, barW = w - 80, barH = 44, y = h * 0.44;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('Memory Buffer Usage (Out of 10,000-Sample RAM Capacity)', padL, y - 14);
    ctx.fillStyle = '#f5f9fe'; ctx.strokeStyle = '#7994ae'; ctx.lineWidth = 2; ctx.fillRect(padL, y, barW, barH); ctx.strokeRect(padL, y, barW, barH);
    const fillW = (N / maxN) * barW;
    ctx.fillStyle = N > 7000 ? '#894800' : '#00694e'; ctx.fillRect(padL + 2, y + 2, Math.max(4, fillW - 4), barH - 4);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 14px monospace'; ctx.fillText(`${N.toLocaleString()} samples (${Math.round(N/100)}%)`, padL + 12, y + 27);
    document.getElementById('p7Caption').innerHTML = `<span>fs = ${fs} Hz, D = ${D} s</span><span>Total Stored Numbers N = ${N.toLocaleString()}</span>`;
  }

  // ==================== RATE VS DURATION MYTH ====================
  function updateP8() {
    const D = parseFloat(document.getElementById('p8D').value), fs = 200, N = Math.round(fs * D);
    document.getElementById('p8Badge').textContent = `D = ${D.toFixed(2)} s`;
    document.getElementById('p8EqMain').innerHTML = `Total Samples N = 200 Hz &times; ${D.toFixed(2)} s = <strong>${N} dots</strong> &nbsp;|&nbsp; Apparent Tone = <strong style="color:#b42332">STILL 20 Hz!</strong>`;
    document.getElementById('p8EqSub').textContent = `True motor frequency = 180 Hz. Clock rate is still stuck at 200 Hz (fN = 100 Hz).`;
    document.getElementById('p8DynInfo').innerHTML = `<strong>Recording for ${D.toFixed(2)} s:</strong> You collected <strong>${N}</strong> samples (${Math.round(D / 0.05)} cycles of the fake 20 Hz wave).`;
    document.getElementById('p8DynVerdict').innerHTML = `<strong>Myth Busted:</strong> More duration D only records MORE of the same <strong>fake 20 Hz alias</strong>!`;
    drawP8();
  }
  function drawP8() {
    const res = setupCanvas(document.getElementById('canvasP8')); if (!res) return;
    const { ctx, w, h } = res, D = parseFloat(document.getElementById('p8D').value), fs = 200;
    ctx.clearRect(0, 0, w, h);
    const padX = 24, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif'; ctx.fillText(`Recorded ${Math.round(fs*D)} Samples Over ${D.toFixed(2)} s — Red Line Still Shows Fake 20 Hz!`, 14, 18);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = '#b42332'; ctx.lineWidth = 2.4; ctx.beginPath();
    for (let i = 0; i <= 260; i++) {
      const t = (i / 260) * D, x = padX + (i / 260) * plotW, y = midY - Math.cos(2 * Math.PI * 20 * t) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    const nMax = Math.round(fs * D);
    for (let n = 0; n <= nMax; n++) {
      const t = n / fs, x = padX + (t / D) * plotW, y = midY - Math.cos(2 * Math.PI * 180 * t) * amp;
      ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p8Caption').innerHTML = `<span>Duration D = ${D.toFixed(2)} s | N = ${nMax} dots</span><span style="color:#b42332">Aliasing STILL 100% present!</span>`;
  }

  // ==================== NYQUIST FREQUENCY ====================
  function updateP9() {
    const fs = parseInt(document.getElementById('p9Fs').value, 10), fN = fs / 2;
    document.getElementById('p9Badge').textContent = `fs = ${fs} Hz`;
    document.getElementById('p9EqMain').innerHTML = `f<sub>N</sub> = <span class="equation__fraction"><span class="equation__numerator">${fs} Hz</span><span class="equation__denominator">2</span></span> = <strong style="color:#00694e">${fN} Hz</strong>`;
    document.getElementById('p9EqSub').textContent = `Safe Unique Zone: 0 to ${fN} Hz  |  Alias Danger Zone: > ${fN} Hz`;
    document.getElementById('p9DynCalc').innerHTML = `<strong>Right now (f<sub>s</sub> = ${fs} Hz):</strong> Speed limit is <strong>${fN} Hz</strong>.`;
    document.getElementById('p9DynEffect').innerHTML = fN >= 400 ? `<strong>Motor Check (400 Hz):</strong> ${fN} Hz covers a 400 Hz band!` : `<strong>Motor Check (400 Hz):</strong> ${fN} Hz is TOO SLOW for a 400 Hz motor band!`;
    drawP9();
  }
  function drawP9() {
    const res = setupCanvas(document.getElementById('canvasP9')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('p9Fs').value, 10), fN = fs / 2;
    ctx.clearRect(0, 0, w, h);
    const padL = 32, barW = w - 64, y = h * 0.44, bh = 46, maxF = 1000;
    const xN = padL + Math.min(1, fN / maxF) * barW;
    ctx.fillStyle = 'rgba(52,211,153,0.22)'; ctx.fillRect(padL, y, xN - padL, bh);
    ctx.fillStyle = 'rgba(248,113,113,0.22)'; ctx.fillRect(xN, y, padL + barW - xN, bh);
    ctx.strokeStyle = '#7994ae'; ctx.lineWidth = 1.6; ctx.strokeRect(padL, y, barW, bh);
    ctx.strokeStyle = '#894800'; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(xN, y - 14); ctx.lineTo(xN, y + bh + 14); ctx.stroke();
    ctx.fillStyle = '#894800'; ctx.font = 'bold 12px monospace'; ctx.fillText(`fN = ${fN} Hz`, xN - 34, y - 20);
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('SAFE UNIQUE ZONE', padL + 8, y + 27);
    if (padL + barW - xN > 95) { ctx.fillStyle = '#b42332'; ctx.fillText('ALIAS ZONE (FOLDS!)', xN + 10, y + 27); }
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0 Hz', padL, y + bh + 28); ctx.fillText('1000 Hz', padL + barW - 44, y + bh + 28);
    document.getElementById('p9Caption').innerHTML = `<span>fs = ${fs} Hz</span><span>Nyquist Speed Limit fN = ${fN} Hz</span>`;
  }

  // ==================== PHASE TRAP AT fs/2 ====================
  function updateP10() {
    const phi = parseInt(document.getElementById('p10Phi').value, 10), rad = (phi * Math.PI) / 180;
    const amp = Math.sin(rad);
    document.getElementById('p10Badge').innerHTML = `&phi; = ${phi}&deg;`;
    document.getElementById('p10EqMain').innerHTML = `x[n] = sin(&pi;n + ${phi}&deg;) = <strong style="color:${phi===0?'#b42332':'#00694e'}">${amp.toFixed(2)}, ${(-amp).toFixed(2)}, ${amp.toFixed(2)}, ${(-amp).toFixed(2)}&hellip;</strong>`;
    document.getElementById('p10EqSub').textContent = `Measured amplitude = sin(${phi}°) = ${amp.toFixed(2)} (True wave amplitude is 1.00!).`;
    document.getElementById('p10DynPhase').innerHTML = `<strong>Phase &phi; = ${phi}&deg;:</strong> ADC measures amplitude <strong>${amp.toFixed(2)}</strong> instead of 1.00.`;
    document.getElementById('p10DynEffect').innerHTML = phi === 0 ? `<strong>TOTAL LOSS!</strong> At &phi; = 0&deg;, EVERY sample lands on zero—you miss a full-strength vibration!` : (phi === 90 ? `<strong>Lucky Phase (90&deg;):</strong> Only this exact phase sees the full 1.00 peak—real sensors never guarantee your phase!` : `<strong>Under-Measured:</strong> You lose ${Math.round((1 - amp) * 100)}% of the real signal's amplitude!`);
    drawP10();
  }
  function drawP10() {
    const res = setupCanvas(document.getElementById('canvasP10')); if (!res) return;
    const { ctx, w, h } = res, phi = parseInt(document.getElementById('p10Phi').value, 10), rad = (phi * Math.PI) / 180;
    ctx.clearRect(0, 0, w, h);
    const padX = 28, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2, cycles = 4;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = 'rgba(56,189,248,0.5)'; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 240; i++) {
      const th = (i / 240) * cycles * 2 * Math.PI, x = padX + (i / 240) * plotW, y = midY - Math.sin(th + rad) * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (let n = 0; n <= cycles * 2; n++) {
      const x = padX + (n / (cycles * 2)) * plotW, v = Math.sin(Math.PI * n + rad), y = midY - v * amp;
      ctx.fillStyle = phi === 0 ? '#b42332' : '#894800'; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p10Caption').innerHTML = `<span>Sampling at EXACTLY f = fs/2</span><span>Measured Peak: ${Math.sin(rad).toFixed(2)} / 1.00</span>`;
  }

  // ==================== TRANSITION ROOM ====================
  function updateP11() {
    const fs = parseInt(document.getElementById('p11Fs').value, 10), fN = fs / 2, B = 400, guard = fN - B;
    document.getElementById('p11Badge').textContent = `fs = ${fs} Hz`;
    document.getElementById('p11EqMain').innerHTML = `Guard Space = f<sub>N</sub> &minus; B = ${fN} &minus; 400 = <strong style="color:${guard===0?'#b42332':'#00694e'}">${guard} Hz</strong>`;
    document.getElementById('p11EqSub').textContent = `Analogue filter must roll off from Pass (400 Hz) to Stop before frequencies fold back into 0–400 Hz.`;
    document.getElementById('p11DynRoom').innerHTML = `<strong>Current Rate (f<sub>s</sub> = ${fs} Hz):</strong> Leaves <strong>${guard} Hz</strong> between B = 400 Hz and f<sub>N</sub> = ${fN} Hz.`;
    document.getElementById('p11DynEffect').innerHTML = guard === 0 ? `<strong>IMPOSSIBLE!</strong> 0 Hz guard space requires an impossible brick-wall analogue filter!` : (guard <= 200 ? `<strong>Tight Guard (${guard} Hz):</strong> Requires a steep, expensive multi-order analogue filter.` : `<strong>Comfortable Guard (${guard} Hz):</strong> Easy, gentle analogue filter roll-off!`);
    drawP11();
  }
  function drawP11() {
    const res = setupCanvas(document.getElementById('canvasP11')); if (!res) return;
    const { ctx, w, h } = res, fs = parseInt(document.getElementById('p11Fs').value, 10), fN = fs / 2, maxF = 1400;
    ctx.clearRect(0, 0, w, h);
    const gX = 34, gW = w - 58, gT = 28, gB = h - 26, gH = gB - gT;
    const xB = gX + (400 / maxF) * gW, xN = gX + Math.min(1, fN / maxF) * gW;
    ctx.fillStyle = 'rgba(52,211,153,0.16)'; ctx.fillRect(gX, gT + 14, xB - gX, gB - gT - 14);
    ctx.fillStyle = 'rgba(251,191,36,0.14)'; ctx.fillRect(xB, gT + 14, Math.max(0, xN - xB), gB - gT - 14);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    // Smooth analogue filter roll-off curve
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.8; ctx.beginPath();
    ctx.moveTo(gX, gT + 14); ctx.lineTo(xB, gT + 14); ctx.lineTo(Math.max(xB + 2, xN), gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('Desired 0–400 Hz', gX + 6, gT + 30);
    ctx.fillStyle = '#894800'; ctx.fillText(`Guard: ${fN - 400} Hz`, xB + 4, gT + 12);
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 14); ctx.fillText('400', xB - 10, gB + 14); ctx.fillText(`fN=${fN}`, xN - 16, gB + 14);
    document.getElementById('p11Caption').innerHTML = `<span>Desired Band B = 400 Hz</span><span>Transition Room = ${fN - 400} Hz</span>`;
  }

  // ==================== ALIASING IMPOSTER ====================
  function updateP13() {
    const f = parseInt(document.getElementById('p13F').value, 10), fs = 200;
    const { fa } = calcAlias(f, fs), aliased = f > 100;
    document.getElementById('p13Badge').textContent = `f = ${f} Hz`;
    document.getElementById('p13EqMain').innerHTML = aliased
      ? `True: <strong>${f} Hz</strong> &rarr; <strong style="color:#b42332">Imposter Alias = ${fa} Hz!</strong>`
      : `True: <strong>${f} Hz</strong> &rarr; <strong style="color:#00694e">True ${f} Hz (No Alias!)</strong>`;
    document.getElementById('p13EqSub').textContent = `Nyquist speed limit fN = 100 Hz (fs = 200 Hz).`;
    document.getElementById('p13DynFreq').innerHTML = `<strong>Input f = ${f} Hz:</strong> ${f <= 100 ? 'Below' : 'ABOVE'} the 100 Hz Nyquist limit.`;
    document.getElementById('p13DynStatus').innerHTML = aliased ? `<strong>Disguise Active:</strong> Appears as a fake <strong>${fa} Hz</strong> wave!` : `<strong>Honest Capture:</strong> Measured wave matches the true ${f} Hz frequency.`;
    drawP13();
  }
  function drawP13() {
    const res = setupCanvas(document.getElementById('canvasP13')); if (!res) return;
    const { ctx, w, h } = res, f = parseInt(document.getElementById('p13F').value, 10), fs = 200;
    const { fa } = calcAlias(f, fs), aliased = f > 100;
    ctx.clearRect(0, 0, w, h);
    const Tview = 0.05, padX = 24, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    ctx.strokeStyle = 'rgba(56,189,248,0.38)'; ctx.lineWidth = 1.6; ctx.beginPath();
    for (let i = 0; i <= 260; i++) { const t = (i / 260) * Tview; const x = padX + (i / 260) * plotW, y = midY - Math.cos(2 * Math.PI * f * t) * amp; i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
    ctx.strokeStyle = aliased ? '#b42332' : '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i <= 260; i++) { const t = (i / 260) * Tview; const x = padX + (i / 260) * plotW, y = midY - Math.cos(2 * Math.PI * fa * t) * amp; i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y); }
    ctx.stroke();
    for (let n = 0; n <= 10; n++) { const t = n / fs; ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(padX + (t / Tview) * plotW, midY - Math.cos(2 * Math.PI * f * t) * amp, 4.4, 0, Math.PI * 2); ctx.fill(); }
    document.getElementById('p13Caption').innerHTML = `<span>True f = ${f} Hz</span><span>Measured = ${fa} Hz (${aliased ? 'ALIASED!' : 'SAFE'})</span>`;
  }

  // ==================== COSINE EQUALITY PROOF ====================
  function updateP14() {
    const n = parseInt(document.getElementById('p14N').value, 10);
    const v180 = Math.cos(2 * Math.PI * 180 * n / 200), v20 = Math.cos(2 * Math.PI * 20 * n / 200);
    document.getElementById('p14Badge').textContent = `n = ${n}`;
    document.getElementById('p14NTxt').textContent = n;
    document.getElementById('p14EqMain').innerHTML = `180 Hz: <strong>${v180.toFixed(4)}</strong> &nbsp;===&nbsp; 20 Hz: <strong style="color:#00694e">${v20.toFixed(4)}</strong>`;
    document.getElementById('p14EqSub').textContent = `Difference = ${Math.abs(v180 - v20).toFixed(6)} (Exact mathematical equality!)`;
    document.getElementById('p14DynStep').innerHTML = `<strong>At n = ${n} (t = ${n * 5} ms):</strong> Both cosines evaluate to <strong>${v20.toFixed(3)}</strong>—100% indistinguishable!`;
    drawP14();
  }
  function drawP14() {
    const res = setupCanvas(document.getElementById('canvasP14')); if (!res) return;
    const { ctx, w, h } = res, nCur = parseInt(document.getElementById('p14N').value, 10);
    ctx.clearRect(0, 0, w, h);
    const padX = 30, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    for (let n = 0; n <= 10; n++) {
      const x = padX + (n / 10) * plotW, v = Math.cos(2 * Math.PI * 20 * n / 200), y = midY - v * amp, isC = n === nCur;
      ctx.strokeStyle = isC ? '#894800' : '#00694e'; ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = isC ? 3.5 : 2;
      ctx.beginPath(); ctx.moveTo(x, midY); ctx.lineTo(x, y); ctx.stroke();
      ctx.beginPath(); ctx.arc(x, y, isC ? 6.5 : 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText(`n=${n}`, x - 10, h - 8);
    }
    document.getElementById('p14Caption').innerHTML = `<span>Sample n = ${nCur} (t = ${nCur*5} ms)</span><span>180 Hz value ≡ 20 Hz value</span>`;
  }

  // ==================== ACCORDION FOLDING RULE ====================
  function updateP15() {
    const f = parseInt(document.getElementById('p15F').value, 10), fs = 1000;
    const { k, fa } = calcAlias(f, fs);
    document.getElementById('p15Badge').textContent = `f = ${f} Hz`;
    document.getElementById('p15EqMain').innerHTML = `f<sub>alias</sub> = | ${f} &minus; ${k}(1000) | = <strong style="color:${f>500?'#894800':'#00694e'}">${fa} Hz</strong>`;
    document.getElementById('p15EqSub').textContent = `Closest multiple of fs = 1000 Hz is ${k * 1000} Hz (k = ${k}).`;
    document.getElementById('p15DynCalc').innerHTML = `<strong>Calculation (f = ${f} Hz):</strong> |${f} &minus; ${k * 1000}| = <strong>${fa} Hz</strong>.`;
    document.getElementById('p15DynZone').innerHTML = f <= 500 ? `<strong>Zone 1 (Safe):</strong> Below f<sub>N</sub> = 500 Hz—no folding!` : `<strong>Folded!</strong> Bounces off the Nyquist wall and lands at <strong>${fa} Hz</strong>!`;
    drawP15();
  }
  function drawP15() {
    const res = setupCanvas(document.getElementById('canvasP15')); if (!res) return;
    const { ctx, w, h } = res, f = parseInt(document.getElementById('p15F').value, 10), fs = 1000, { fa } = calcAlias(f, fs);
    ctx.clearRect(0, 0, w, h);
    const gX = 42, gW = w - 64, gT = 26, gB = h - 28, gH = gB - gT, maxF = 2500;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('Accordion Folding Triangle: True Input f (x-axis) → Apparent Alias f_alias (y-axis)', gX, 16);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    // Draw folding zigzag
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i <= 250; i++) {
      const fi = (i / 250) * maxF, a = calcAlias(fi, fs).fa;
      const px = gX + (fi / maxF) * gW, py = gB - (a / 550) * gH;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
    // Highlight current point
    const cx = gX + (f / maxF) * gW, cy = gB - (fa / 550) * gH;
    ctx.strokeStyle = 'rgba(251,191,36,0.5)'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(cx, gB); ctx.lineTo(cx, cy); ctx.lineTo(gX, cy); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#415975'; ctx.font = '9.5px monospace';
    [0, 500, 1000, 1500, 2000, 2500].forEach(v => ctx.fillText(v, gX + (v / maxF) * gW - 10, gB + 14));
    ctx.fillText('500', 12, gB - (500 / 550) * gH + 4); ctx.fillText('0', 24, gB + 4);
    document.getElementById('p15Caption').innerHTML = `<span>True Input f = ${f} Hz</span><span>Folded Output f_alias = ${fa} Hz</span>`;
  }

  // ==================== PREFILTER BEFORE DOWNSAMPLING ====================
  let p18Mode = 'raw';
  function setP18Mode(m) {
    p18Mode = m;
    document.getElementById('p18BtnRaw').className = m === 'raw' ? 'experiment__action experiment__action--risk' : 'experiment__action';
    document.getElementById('p18BtnPre').className = m === 'pre' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    if (m === 'raw') {
      document.getElementById('p18EqMain').innerHTML = `Raw Slice x[::5] &rArr; 180 Hz component folds into <strong style="color:#b42332">Fake 20 Hz!</strong>`;
      document.getElementById('p18EqSub').textContent = `Keeping every 5th dot without prefiltering introduces brand-new downsampling aliasing.`;
      document.getElementById('p18DynMode').innerHTML = `<strong>Raw Slicing:</strong> Original 1000 Hz recording had a real 180 Hz tone—slicing turned it into a fake 20 Hz wave!`;
      document.getElementById('p18DynCaution').innerHTML = `<strong>Warning:</strong> Never downsample raw vibration data without prefiltering first!`;
    } else {
      document.getElementById('p18EqMain').innerHTML = `Prefilter (&lt;100 Hz) THEN Slice &rArr; <strong style="color:#00694e">180 Hz Removed, No Fake 20 Hz!</strong>`;
      document.getElementById('p18EqSub').textContent = `Prefiltering protects the NEW 200 Hz rate (but cannot fix original ADC aliasing).`;
      document.getElementById('p18DynMode').innerHTML = `<strong>Prefiltered Reduction:</strong> High-frequency 180 Hz component is removed BEFORE dropping dots.`;
      document.getElementById('p18DynCaution').innerHTML = `<strong>Clean Output:</strong> Only genuine low-frequency content (< 100 Hz) survives!`;
    }
    drawP18();
  }
  function drawP18() {
    const res = setupCanvas(document.getElementById('canvasP18')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const padX = 24, midY = h * 0.54, amp = h * 0.34, plotW = w - padX * 2, Tview = 0.05;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX, midY); ctx.lineTo(w - padX, midY); ctx.stroke();
    // Original 1000 Hz signal = slow 10 Hz (0.3) + fast 180 Hz (0.65)
    ctx.strokeStyle = 'rgba(56,189,248,0.35)'; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let i = 0; i <= 250; i++) {
      const t = (i / 250) * Tview, v = 0.3 * Math.sin(2 * Math.PI * 10 * t) + 0.65 * Math.cos(2 * Math.PI * 180 * t);
      const x = padX + (i / 250) * plotW, y = midY - v * amp;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    // Downsampled at 200 Hz
    ctx.strokeStyle = p18Mode === 'raw' ? '#b42332' : '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let n = 0; n <= 10; n++) {
      const t = n / 200, v = p18Mode === 'raw'
        ? (0.3 * Math.sin(2 * Math.PI * 10 * t) + 0.65 * Math.cos(2 * Math.PI * 180 * t))
        : (0.3 * Math.sin(2 * Math.PI * 10 * t));
      const x = padX + (t / Tview) * plotW, y = midY - v * amp;
      n === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (let n = 0; n <= 10; n++) {
      const t = n / 200, v = p18Mode === 'raw'
        ? (0.3 * Math.sin(2 * Math.PI * 10 * t) + 0.65 * Math.cos(2 * Math.PI * 180 * t))
        : (0.3 * Math.sin(2 * Math.PI * 10 * t));
      ctx.fillStyle = '#894800'; ctx.beginPath(); ctx.arc(padX + (t / Tview) * plotW, midY - v * amp, 4.5, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p18Caption').innerHTML = p18Mode === 'raw'
      ? `<span>Raw x[::5]: Fake 20 Hz alias dominates!</span>`
      : `<span>Prefiltered: True slow 10 Hz trend cleanly revealed!</span>`;
  }

  // ==================== ANALOGUE ANTIALIAS FILTER ====================
  function updateP19() {
    const att = parseInt(document.getElementById('p19Att').value, 10);
    const lin = Math.pow(10, -att / 20);
    document.getElementById('p19Badge').textContent = `Atten: ${att} dB`;
    document.getElementById('p19EqMain').innerHTML = `1800 Hz Residue = 10<sup>&minus;${att}/20</sup> = <strong style="color:${att>=30?'#00694e':'#b42332'}">${(lin * 100).toFixed(1)}%</strong> of original height`;
    document.getElementById('p19EqSub').textContent = `Whatever leaks past the analogue filter folds down to 200 Hz inside the 0–400 Hz band!`;
    document.getElementById('p19DynAtt').innerHTML = `<strong>Current Attenuation (${att} dB):</strong> 1800 Hz interference shrinks to <strong>${(lin * 100).toFixed(1)}%</strong> before reaching the ADC.`;
    document.getElementById('p19DynEffect').innerHTML = att === 0 ? `<strong>No Protection (0 dB):</strong> Full 100% interference aliases straight into your 0–400 Hz data!` : (att >= 30 ? `<strong>Well Protected (${att} dB):</strong> Folded residue is crushed to ${(lin*100).toFixed(1)}%—negligible!` : `<strong>Partial (${att} dB):</strong> Still leaves ${(lin*100).toFixed(1)}% alias leak—need steeper filter or higher f<sub>s</sub>!`);
    drawP19();
  }
  function drawP19() {
    const res = setupCanvas(document.getElementById('canvasP19')); if (!res) return;
    const { ctx, w, h } = res, att = parseInt(document.getElementById('p19Att').value, 10), lin = Math.pow(10, -att / 20);
    ctx.clearRect(0, 0, w, h);
    const padL = 40, baseY = h * 0.78, maxH = h * 0.56, barW = 76;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(padL, baseY); ctx.lineTo(w - padL, baseY); ctx.stroke();
    // Bar 1: Desired 200 Hz signal (height 1.0)
    const x1 = w * 0.30, x2 = w * 0.68;
    ctx.fillStyle = 'rgba(52,211,153,0.45)'; ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.4;
    ctx.fillRect(x1 - barW / 2, baseY - maxH, barW, maxH); ctx.strokeRect(x1 - barW / 2, baseY - maxH, barW, maxH);
    ctx.fillStyle = '#12304f'; ctx.font = 'bold 12px monospace'; ctx.fillText('100%', x1 - 16, baseY - maxH - 8);
    ctx.fillStyle = '#00694e'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('Desired Band (0–400 Hz)', x1 - 64, baseY + 18);
    // Bar 2: Leaked 1800 Hz alias residue
    const bh2 = Math.max(4, lin * maxH);
    ctx.fillStyle = att >= 30 ? 'rgba(56,189,248,0.45)' : 'rgba(248,113,113,0.5)'; ctx.strokeStyle = att >= 30 ? '#155ea5' : '#b42332';
    ctx.fillRect(x2 - barW / 2, baseY - bh2, barW, bh2); ctx.strokeRect(x2 - barW / 2, baseY - bh2, barW, bh2);
    ctx.fillStyle = '#12304f'; ctx.font = 'bold 12px monospace'; ctx.fillText(`${(lin * 100).toFixed(1)}%`, x2 - 18, baseY - bh2 - 8);
    ctx.fillStyle = att >= 30 ? '#155ea5' : '#b42332'; ctx.font = 'bold 11px sans-serif'; ctx.fillText('Aliased 1800 Hz Residue', x2 - 64, baseY + 18);
    document.getElementById('p19Caption').innerHTML = `<span>Analogue Attenuation: ${att} dB</span><span>Leaked Alias Height: ${(lin*100).toFixed(1)}%</span>`;
  }

  // ==================== COMPARATOR 800 vs 1000 vs 5000 Hz ====================
  let cmpFs = 800;
  function setCmpFs(fs) {
    cmpFs = fs;
    [800, 1000, 5000].forEach(v => document.getElementById('cmpBtn' + v).className = (v === fs) ? (v === 800 ? 'experiment__action experiment__action--risk' : 'experiment__action experiment__action--primary') : 'experiment__action');
    const info = {
      800: { eq: 'f_s = 800 Hz → f_N = 400 Hz (0 Hz Transition Room!)', sub: 'Violates strict fs > 2B; 1800 Hz folds straight to 200 Hz!', n: '<strong>Nyquist:</strong> f<sub>N</sub> = 400 Hz (right on top of B = 400 Hz!).', a: '<strong>1800 Hz Alias:</strong> |1800 &minus; 2(800)| = <strong>200 Hz</strong> (hits desired band!).', v: '<strong>Verdict:</strong> <span class="dsp_lesson__warning_term">REJECT!</span> Zero guard space + phase ambiguity at 400 Hz.' },
      1000: { eq: 'f_s = 1000 Hz → f_N = 500 Hz (100 Hz Guard Room)', sub: 'Defensible ONLY IF analogue antialias filter strongly attenuates 1800 Hz!', n: '<strong>Nyquist:</strong> f<sub>N</sub> = 500 Hz (100 Hz guard above 400 Hz).', a: '<strong>1800 Hz Alias:</strong> |1800 &minus; 2(1000)| = <strong>200 Hz</strong> if unblocked!', v: '<strong>Verdict:</strong> <span class="dsp_lesson__parameter">CONDITIONAL!</span> Valid only with verified analogue attenuation at 1800 Hz.' },
      5000: { eq: 'f_s = 5000 Hz → f_N = 2500 Hz (2100 Hz Guard Room!)', sub: '1800 Hz stays completely un-aliased (1800 < 2500 Hz)!', n: '<strong>Nyquist:</strong> f<sub>N</sub> = 2500 Hz (huge 2100 Hz transition space!).', a: '<strong>1800 Hz Tone:</strong> Stays honestly at <strong>1800 Hz</strong> (zero aliasing into 0–400 Hz!).', v: '<strong>Verdict:</strong> <span class="dsp_lesson__result">STRONGEST!</span> Easy analogue filter + captures 1800 Hz cleanly (costs 5× more data).' }
    }[fs];
    document.getElementById('cmpEqMain').textContent = info.eq;
    document.getElementById('cmpEqSub').textContent = info.sub;
    document.getElementById('cmpNyq').innerHTML = info.n;
    document.getElementById('cmpAlias').innerHTML = info.a;
    document.getElementById('cmpVerdict').innerHTML = info.v;
    drawP20();
  }
  function drawP20() {
    const res = setupCanvas(document.getElementById('canvasP20')); if (!res) return;
    const { ctx, w, h } = res, fN = cmpFs / 2, maxF = 2600;
    ctx.clearRect(0, 0, w, h);
    const gX = 30, gW = w - 54, baseY = h * 0.74, topY = 30;
    const x400 = gX + (400 / maxF) * gW, xN = gX + Math.min(1, fN / maxF) * gW, x1800 = gX + (1800 / maxF) * gW;
    ctx.fillStyle = 'rgba(52,211,153,0.18)'; ctx.fillRect(gX, topY, x400 - gX, baseY - topY);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, baseY); ctx.lineTo(gX + gW, baseY); ctx.stroke();
    // Nyquist wall
    ctx.strokeStyle = '#894800'; ctx.lineWidth = 2.6; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(xN, topY - 6); ctx.lineTo(xN, baseY + 6); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#894800'; ctx.font = 'bold 11px monospace'; ctx.fillText(`fN=${fN} Hz`, xN - 26, topY - 10);
    // 1800 Hz interference stem
    ctx.strokeStyle = cmpFs === 5000 ? '#155ea5' : '#b42332'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(x1800, baseY); ctx.lineTo(x1800, topY + 26); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('1800 Hz', x1800 - 22, topY + 20);
    // Folded arrow if aliased
    if (cmpFs < 5000) {
      const x200 = gX + (200 / maxF) * gW;
      ctx.strokeStyle = '#b42332'; ctx.lineWidth = 2; ctx.beginPath();
      ctx.moveTo(x1800, topY + 34); ctx.quadraticCurveTo((x1800 + x200) / 2, topY - 6, x200, topY + 42); ctx.stroke();
      ctx.fillStyle = '#b42332'; ctx.fillText('FOLDS TO 200 Hz!', x200 - 12, topY + 36);
    }
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace';
    ctx.fillText('0', gX, baseY + 15); ctx.fillText('400 Hz', x400 - 16, baseY + 15); ctx.fillText('1800 Hz', x1800 - 18, baseY + 15); ctx.fillText('2600 Hz', gX + gW - 36, baseY + 15);
    document.getElementById('cmpCaption').innerHTML = `<span>Selected: fs = ${cmpFs} Hz (fN = ${fN} Hz)</span><span>${cmpFs===5000?'1800 Hz stays un-aliased ✓':'1800 Hz folds into 200 Hz if unblocked!'}</span>`;
  }

  // ==================== QUIZZES & SCENARIOS ====================
  function checkQuiz(btn, qid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + qid); fb.style.color = ok ? '#00694e' : '#b42332';
    if (qid === 'c1') fb.textContent = ok ? 'Correct! Ts=1/1000=1 ms, fN=1000/2=500 Hz, N=1000×3=3000.' : 'Check formulas: Ts = 1/fs, fN = fs/2, N = fs · D.';
    if (qid === 'c2') fb.textContent = ok ? 'Spot on! Unknown phase can hit all zeros and real filters need transition room.' : 'Remember Page ' + topicPosition('21759a') + ' (phase trap) and Page ' + topicPosition('1153ab') + ' (braking distance)!';
  }
  function checkScen(btn, sid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + sid); fb.style.color = ok ? '#00694e' : '#b42332';
    const m = {
      s1: ok ? 'Correct! 800 Hz puts fN=400 Hz right on B (0 guard space & phase trap).' : '800 Hz is the indefensible one because fN = 400 Hz leaves 0 Hz guard space!',
      s2: ok ? 'Correct! Once 180 Hz aliases to 20 Hz, software cannot separate them.' : 'Careful! Digital LPF sees a 20 Hz wave and lets it pass—aliasing is irreversible!',
      s3: ok ? 'Correct! Minute-averaged loggers cannot infer fast switching harmonics.' : 'Remember Page ' + topicPosition('6e0f1e') + ': logging longer never fixes an inadequate sample rate!',
      s4: ok ? 'Correct! It reports a downsampling operation, not a physical motor diagnosis.' : 'Disappearance after prefiltering proves aliasing above the new fN, not a cured fault!'
    };
    fb.textContent = m[sid];
  }
  function checkExit(btn, eid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + eid); fb.style.color = ok ? '#00694e' : '#b42332';
    if (eid === 'e1') fb.textContent = ok ? 'Correct! Ts = 1 / 2000 Hz = 0.0005 s = 0.5 ms.' : 'Compute 1 / 2000 s = 0.0005 s = 0.5 ms.';
    if (eid === 'e2') fb.textContent = ok ? 'Correct! |900 − 1000| = 100 Hz.' : 'Use folding rule: |900 − 1(1000)| = 100 Hz.';
    if (eid === 'e3') fb.textContent = ok ? 'Correct! Analogue LPF before ADC (and digital prefilter before later rate reduction).' : 'Protection MUST come BEFORE sampling (ADC) or rate reduction!';
  }
  const finalAns = {};
  function checkFinal(btn, qid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    finalAns[qid] = ok;
    document.getElementById('finalScore').textContent = `Score: ${Object.values(finalAns).filter(Boolean).length} / 6`;
    const fb = document.getElementById('fb-' + qid); fb.style.color = ok ? '#00694e' : '#b42332';
    const m = {
      f1: ok ? 'Correct! f = 1/0.01 = 100 Hz.' : 'Use f = 1/T = 1/0.01 = 100 Hz.',
      f2: ok ? 'Correct! 1000 × 2 = 2000 samples.' : 'Use N = fs · D = 1000 × 2.',
      f3: ok ? 'Correct! |180 − 200| = 20 Hz.' : 'Use |180 − 200| = 20 Hz.',
      f4: ok ? 'Correct! sin(πn) = 0 for every n!' : 'Check Page ' + topicPosition('21759a') + ': sin(πn) hits zero every time!',
      f5: ok ? 'Correct! |1800 − 2000| = 200 Hz.' : 'Use |1800 − 2(1000)| = 200 Hz!',
      f6: ok ? 'Correct! Duration D cannot replace rate fs.' : 'More duration only collects more aliased dots!'
    };
    fb.textContent = m[qid];
  }

  // ==================== REDRAW & INIT ====================
  function redrawCurrent() {
    const map = {
      1: drawP2, 2: drawP3,
      3: drawNew1, 4: drawNew2, 5: drawNew3, 6: drawNew4,
      8: drawP5, 9: drawP6, 10: drawP7, 11: drawP8,
      12: drawP9, 13: drawP10, 14: drawP11,
      16: drawP13, 17: drawP14, 18: drawP15,
      21: drawP18, 22: drawP19, 23: drawP20
    };
    if (map[currentSlide]) map[currentSlide]();
  }


  // ==================== DETAIL POP-UP MODAL & SPEED HELPER ====================
  const detailContent = {
    motor: {
      tag: 'Application 1 • Motor Housing Vibration',
      title: 'Do We Want Both 100 Hz and 1800 Hz? — Engineering Goal',
      want: 'We <strong>ONLY want to measure the 0–400 Hz motor housing oscillation</strong> (shown here as the smooth 100 Hz hum in m/s²). That band contains the mechanical motion the engineering team actually cares about.',
      avoid: 'We do <strong>NOT</strong> want the <strong>1800 Hz gear/switching rattle</strong> contaminating our 0–400 Hz band! The problem is that the accelerometer bolted onto the motor physically feels <em>both</em> shakes together (Track 3).',
      goal: 'Show students how an inadequate clock (e.g., <strong>f<sub>s</sub> = 1000 Hz</strong> without an analogue antialias filter) folds the unwanted 1800 Hz rattle into a <strong>fake 200 Hz wobble</strong> right inside the 0–400 Hz band. Raising <strong>f<sub>s</sub> to 5000 Hz</strong> (or adding a strong analogue lowpass filter before the ADC) prevents 1800 Hz from ever corrupting 0–400 Hz!',
      limit: 'Sampling theory only ensures valid acquired numbers—neither a 200 Hz trace nor a changed plot proves a motor fault by itself. You still need accelerometer calibration, proper mounting, actual analogue filter response, motor speed/load logs, and high-rate evidence.'
    },
    audio: {
      tag: 'Application 2 • Audio & Acoustic Capture',
      title: 'Protecting Acoustic Bandwidth — Engineering Goal',
      want: 'We want to record <strong>true audible sound pressure waves (Pa)</strong> within our target acoustic bandwidth—faithfully preserving the real pitch without inventing phantom bass.',
      avoid: 'We do <strong>NOT</strong> want high-frequency sounds above the Nyquist limit (like a 3500 Hz whistle or ultrasonic hiss when f<sub>s</sub> = 4000 Hz) folding downward into a <strong>fake low-pitched rumble</strong> (500 Hz) that never existed in the room.',
      goal: 'Help students visualize how air-pressure ripples push a microphone diaphragm, and why matching the acquisition clock (plus an analogue antialias filter) to the instrument’s <em>alias-free bandwidth</em> keeps recorded audio honest.',
      limit: 'Digital audio counts in an array do <strong>NOT</strong> establish physical sound pressure in Pascals (Pa) without microphone calibration. Sensor saturation (clipping) and clock drift remain separate instrumentation checks.'
    },
    pv: {
      tag: 'Application 3 • Solar PV Inverter Ripple',
      title: 'Slow Energy Logging vs. Fast Ripple Capture — Engineering Goal',
      want: 'Match the measurement tool to the question: use a <strong>high-rate isolated digitizer</strong> if you want to measure <strong>rapid inverter switching voltage ripple (V)</strong>; use a coarse logger <em>only</em> if you want slow daily energy trends (kWh).',
      avoid: 'We do <strong>NOT</strong> want to mistake aliased switching ripple for a slow oscillation, nor try to guess high-frequency inverter harmonics from a slow 1-minute energy logger.',
      goal: 'Demonstrate visually that a slow 1-minute logger only captures smooth cloud drift and is completely blind to fast switching ripple—helping power engineers decide when a separate high-rate capture is needed.',
      limit: 'Zero harmonic inference can be made from minute-averaged PV data. Safety-rated differential voltage probes and isolated digitizers installed by qualified laboratory staff are mandatory prerequisites.'
    },
    wheel: {
      tag: 'Application 4 • Spinning Wheels & Microcontrollers',
      title: 'Why Camera & MCU Clocks Need Exact Timing — Engineering Goal',
      want: 'We want to measure the <strong>true rotational speed AND direction</strong> (clockwise vs. counter-clockwise) of a spinning wheel or motor shaft using a camera or microcontroller (MCU) timer-triggered ADC.',
      avoid: 'We do <strong>NOT</strong> want the <strong>wagon-wheel illusion</strong>, where sampling slower than 2&times; the rotation speed makes a forward-spinning wheel appear frozen (0 rev/s) or spinning backwards!',
      goal: 'Give students an unforgettable visual intuition for signed aliasing (<em>f &minus; k f<sub>s</sub></em>) and explain why embedded engineers must specify an MCU ADC timer rate strictly above 2&times; the maximum signal frequency (plus front-end antialiasing).',
      limit: 'Timer sample rate must be balanced against microcontroller RAM (<em>N = f<sub>s</sub> &middot; D</em>) and throughput limits; hardware ADC register programming and circuit design are coordinated with the Microcontrollers elective.'
    }
  };

  function openDetailModal(key) {
    const d = detailContent[key];
    if (!d) return;
    document.getElementById('modalTag').textContent = d.tag;
    document.getElementById('modalTitle').textContent = d.title;
    document.getElementById('modalWant').innerHTML = d.want;
    document.getElementById('modalAvoid').innerHTML = d.avoid;
    document.getElementById('modalGoal').innerHTML = d.goal;
    document.getElementById('modalLimit').innerHTML = d.limit;
    document.getElementById('detailModal').classList.add('engineering_brief__dialog--open');
  }

  function closeDetailModal() {
    document.getElementById('detailModal').classList.remove('engineering_brief__dialog--open');
  }

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeDetailModal();
  });

  function updateSpd(sliderId, badgeId) {
    return function() {
      const v = parseFloat(document.getElementById(sliderId).value);
      document.getElementById(badgeId).innerHTML = `${v.toFixed(1)}&times;`;
    };
  }

  // ==================== MASTER ANIMATION LOOP ====================
  function animLoop(ts) {
    if (!p3LastTs) p3LastTs = ts;
    const dt = Math.min(0.05, (ts - p3LastTs) / 1000);
    p3LastTs = ts;

    // Slide 3 (index 2): Hummingbird vs Slow Bird
    if (currentSlide === 2 && p3Playing) {
      const spd = parseFloat(document.getElementById('p3Spd').value);
      const prevN = Math.floor(p3SimTime / 0.005 + 1e-9);
      p3SimTime += dt * (0.005 / 0.70) * spd;
      if (p3SimTime >= 0.10) p3SimTime -= 0.10;
      const nextN = Math.floor(p3SimTime / 0.005 + 1e-9);
      if (nextN !== prevN) { p3SnapIndex = nextN; p3FlashAlpha = 1.0; }
      else { p3FlashAlpha = Math.max(0, p3FlashAlpha - dt * 1.45 * spd); }
      drawP3();
    }
    // Slide 4 (index 3): Motor Housing Vibration
    if (currentSlide === 3 && n1Play) {
      const s1 = parseFloat(document.getElementById('n1Spd').value);
      n1Time += dt * s1;
      drawNew1();
    }
    // Slide 5 (index 4): Audio & Acoustic Capture
    if (currentSlide === 4 && n2Play) {
      const s2 = parseFloat(document.getElementById('n2Spd').value);
      n2Time += dt * s2;
      drawNew2();
    }
    // Slide 6 (index 5): Solar PV Inverter Ripple
    if (currentSlide === 5 && n3Play) {
      const s3 = parseFloat(document.getElementById('n3Spd').value);
      n3Time += dt * s3;
      drawNew3();
    }
    // Slide 7 (index 6): Spinning Wheel & MCU Timer
    if (currentSlide === 6 && n4Play) {
      const rps = parseInt(document.getElementById('pNew4Rps').value, 10);
      const fs = parseInt(document.getElementById('pNew4Fs').value, 10);
      const s4 = parseFloat(document.getElementById('n4Spd').value);
      const dtScaled = dt * s4;
      n4Time += dtScaled;
      n4RealAng += dtScaled * (rps / 4) * Math.PI * 2;
      n4FrameAccum += dtScaled;
      const snapPeriod = 4 / fs;
      while (n4FrameAccum >= snapPeriod) {
        n4FrameAccum -= snapPeriod;
        n4SnapAng = n4RealAng;
      }
      drawNew4();
    }
    requestAnimationFrame(animLoop);
  }

  updateP2(); setP3Mode('blink'); updateP3Speed();
  syncN1Buttons(); syncN2Buttons(); syncN3Buttons(); syncN4Buttons(); updateNew1(); updateNew2(); updateNew3(); updateNew4();
  updateP5(); updateP6(); updateP7(); updateP8();
  updateP9(); updateP10(); updateP11(); updateP13(); updateP14(); updateP15();
  setP18Mode('raw'); updateP19(); setCmpFs(800);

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
