
Scene.register('why-ultrasound', (() => {
  let parts, step, start, previousStep, previousFill, cableLength;
  const stripLength = 416;
  const markSpacing = 52;
  const acousticTravel = 2;
  const ringInterval = 0.12;
  const cycleDuration = 3.4;
  const captureDuration = 2.7;
  const lastMark = 8;
  const clamp = x => Math.max(0, Math.min(1, x));
  const set = (key, attr, value) => parts[key].setAttribute(attr, value);
  return {
    setup(api) {
      parts = {};
      for (const el of api.slide.querySelectorAll('[id^="why-ultrasound-"]')) {
        parts[el.id.slice('why-ultrasound-'.length)] = el;
      }
      cableLength = parts.wire.getTotalLength();
      previousFill = 0;
      previousStep = 1;
      step = 1;
      start = 0;
    },
    step(n, api) {
      previousStep = step;
      previousFill = step === 1 ? Math.min(0.9, api.stepStarted / captureDuration) : 1;
      step = n;
      start = api.stepStarted;
    },
    draw(api, t) {
      const elapsed = t - start;
      const phase = t % cycleDuration;
      animateBurst(phase);
      animateReceiver(phase);
      animateCapture(t, elapsed);
      animateRuler(elapsed);
      animatePointer(elapsed);
    },
    dispose() {
      parts = null;
    }
  };
  
  function animateBurst(phase) {
      // The mouth oscillates as each crest leaves the horn.
      const emission = clamp(1 - phase / 0.9);
      const send = Math.sin(phase * 38) * emission;
      set('horn', 'transform', 'translate(' + 3 * send + ' 0)');
      for (let i = 0; i < 6; i++) {
        const u = (phase - i * ringInterval) / acousticTravel;
        // Spread each wavefront as it leaves the aperture, keeping its centre on the axis.
        const distance = clamp(u);
        const radius = 0.76 + 0.24 * distance;
        const centre = 638;
        const offset = 458 + 288 * distance;
        const transform = 'translate(' + offset + ' ' + centre + ') scale(1 ' + radius + ') translate(0 -638)';
        set('ring' + i, 'transform', transform);
        set('ring' + i, 'opacity', clamp(10 * u) * clamp(12 * (1 - u)));
      }
      }

  function animateReceiver(phase) {
      // The leading crest reaches the grille before the cable signal travels.
      const receive = clamp(1 - Math.abs(phase - 2.32) / 0.46);
      set('receiver', 'transform', 'translate(' + 2 * receive * Math.sin(38 * phase) + ' 0)');
      const transmission = clamp((phase - acousticTravel) / 0.9);
      const point = parts.wire.getPointAtLength(transmission * cableLength);
      set('signal', 'transform', 'translate(' + point.x + ' ' + point.y + ')');
      set('signal', 'opacity', clamp(12 * transmission) * clamp(12 * (1 - transmission)));
  }

  function animateCapture(t, elapsed) {
      // Keep the completed trace visible when replaying the scan.
      const initial = Math.min(0.9, t / captureDuration);
      const finish = clamp(elapsed / 0.46);
      const fill = step === 1 ? initial : step === 2 ? previousFill + (1 - previousFill) * finish : 1;
      // The scan head tracks a fresh burst independently of the stored strip.
      const replay = (t % cycleDuration) / cycleDuration;
      const scan = step === 3 ? replay : fill;
      const x = stripLength * scan;
      
      const fraction = (x % 13) / 13;
      const direction = Math.floor(x / 13) % 2 === 0 ? -1 : 1;
      const height = 418 + direction * 154 * fraction * (1 - fraction);
      parts.cursor.lastElementChild.setAttribute('cy', height);
      set('cursor', 'transform', 'translate(' + x + ' 0)');
      const edge = clamp((stripLength - x) / 12);
      set('cursor', 'opacity', step === 3 ? edge * clamp(x / 12) : edge);
      set('width', 'width', 416 * fill);
      
  }

  function animateRuler(elapsed, progress) {
      // A direct jump to step three includes the entire graduated scale.
      const ready = step > 2 || (step === 2 && previousStep > 2);
      const reveal = step < 2 ? -2 : ready ? 3 : elapsed - 0.46;
      const baseline = 666;
      set('ruler', 'opacity', clamp(reveal * 6));
      for (let i = 0; i < 9; i++) {
        const rise = clamp((reveal - i * 0.1) * 10);
        const growth = 1 - (1 - rise) ** 3;
        const transform = 'translate(0 ' + baseline + ') scale(1 ' + growth + ') translate(0 -' + baseline + ')';
        set('tick' + i, 'opacity', rise);
        set('tick' + i, 'transform', transform);
      }
      set('gap', 'opacity', clamp((reveal - 0.95) * 4));
      set('bracket', 'transform', 'translate(1366 0) scale(' + clamp((reveal - 0.95) * 4) + ' 1) translate(-1366 0)');
      }

  function animatePointer(elapsed) {
      // Rest on each mark, then travel exactly one interval.
      const hop = elapsed * 2.3 % (2 * lastMark);
      const part = clamp((hop % 1 - 0.35) / 0.65);
      const index = lastMark - Math.abs(lastMark - Math.floor(hop) - part);
      const horizontal = 1184 + index * markSpacing;
      const lift = 12 * Math.sin(Math.PI * part);
      const vertical = 681 + lift * 0.75;
      set('pointer', 'opacity', step === 3 ? 1 : 0);
      set('pointer', 'transform', 'translate(' + horizontal + ' ' + vertical + ')');
  }
})());
