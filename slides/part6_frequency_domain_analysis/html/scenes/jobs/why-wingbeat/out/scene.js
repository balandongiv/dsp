Scene.register('why-wingbeat', (() => {
  let parts;
  let step = 1;

  return {
    setup(api) {
      const names = 'grille wing0 wing1 antenna0 antenna1 study pin overtones cursor number pulse0 pulse1 pulse2'.split(' ');
      parts = Object.fromEntries(names.map(name => [
        name, api.slide.querySelector('#why-wingbeat-' + name)
      ]));
    },

    step(n, api) {
      step = n;
    },

    draw(api, t, dt) {
      // The one-second demonstration is an illustration of motion.
      // The reported median belongs only to the study ruler.
      const screenPeriod = 1;
      const cycle = t / screenPeriod;
      const phase = cycle - Math.floor(cycle);
      const angle = phase * Math.PI * 2;
      const downstroke = (1 - Math.cos(angle)) / 2;
      const hingeX = 1324;
      const hingeY = 441;
      const hinge = 'translate(' + hingeX + ' ' + hingeY + ') ';
      const rearWing = -10 + 31 * downstroke;
      const frontWing = -4 + 38 * downstroke;
      parts.wing0.setAttribute('transform', hinge + 'rotate(' + rearWing + ')');
      parts.wing1.setAttribute('transform', hinge + 'rotate(' + frontWing + ')');

      // A slight flex at the antenna roots follows the stroke.
      const flex = Math.sin(angle - 0.4);
      parts.antenna0.setAttribute('transform', 'rotate(' + 2 * flex + ' 1142 475)');
      parts.antenna1.setAttribute('transform', 'rotate(' + 1.5 * flex + ' 1142 475)');

      // The microphone holes are on the bottom edge of the rotated case.
      // Convert their local centre to slide coordinates before interpolating.
      const tilt = -4 * Math.PI / 180;
      const micX = 505 + 0.84 * (246 * Math.cos(tilt) - 128 * Math.sin(tilt));
      const micY = 686 + 0.84 * (246 * Math.sin(tilt) + 128 * Math.cos(tilt));
      // The sound travels to the grille, not the camera or the screen.
      // Use the same local point to accent the microphone at reception.
      const grille = parts.grille;
      const received = Math.max(0, 1 - Math.abs(phase - 0.82) / 0.11);
      const holeRadius = 4 + 1.6 * received;
      for (const aperture of grille.children) {
        aperture.setAttribute('r', holeRadius);
        aperture.setAttribute('fill', received > 0.2 ? 'var(--sk-blue-mid)' : 'var(--sk-card)');
      }
      const run = micX - hingeX;
      const rise = micY - hingeY;
      const direction = Math.atan2(rise, run) * 180 / Math.PI - 180;
      const pulseDuration = 0.82;
      const interval = 0.065;
      for (let index = 0; index < 3; index++) {
        const pulse = parts['pulse' + index];
        const age = phase - interval * index;
        const fraction = Math.max(0, Math.min(1, age / pulseDuration));
        const x = hingeX + run * fraction;
        const y = hingeY + rise * fraction;
        const scale = 0.48 + 0.68 * fraction;
        const turn = 'rotate(' + direction + ')';
        const move = 'translate(' + x + ' ' + y + ')';
        pulse.setAttribute('transform', move + turn + ' scale(' + scale + ')');
        const launch = Math.min(1, fraction / 0.12);
        const arrival = Math.min(1, (1 - fraction) / 0.13);
        pulse.setAttribute('opacity', launch * arrival);
      }

      // A direct jump to the last step starts with the study already visible.
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const smooth = value => {
        const u = Math.min(1, Math.max(0, value));
        return u * u * (3 - 2 * u);
      };
      const studyVisible = step >= 2;
      parts.study.setAttribute('visibility', studyVisible ? 'visible' : 'hidden');
      const growth = step === 2 ? smooth(elapsed / 0.6) : 1;
      const base = 'translate(0 53) scale(1 ' + growth + ') translate(0 -53)';
      parts.pin.setAttribute('transform', base);
      parts.number.setAttribute('opacity', growth);
      const slide = step === 2 ? smooth((elapsed - 0.48) / 0.55) : 1;
      parts.overtones.setAttribute('transform', 'translate(0 ' + (1 - slide) * 65 + ')');
      parts.overtones.setAttribute('opacity', slide);

      // Keep the cursor on the overtone until the next pulse is in flight.
      // It then travels back to the base pin, arriving with that pulse.
      const firstLaunch = Math.ceil((api.stepStarted || 0) / screenPeriod) * screenPeriod;
      const returnStart = firstLaunch + 0.18;
      const returnEnd = firstLaunch + pulseDuration;
      const returnTime = (t - returnStart) / (returnEnd - returnStart);
      const returnFraction = step >= 3 ? smooth(returnTime) : 0;
      const outward = step === 2 ? smooth((elapsed - 0.6) / 0.44) : 1;
      const cursorDistance = 379 * outward * (1 - returnFraction);
      parts.cursor.setAttribute('transform', 'translate(' + cursorDistance + ' 0)');
      parts.cursor.setAttribute('opacity', growth);
      const contact = Math.max(0, 1 - Math.abs(phase - pulseDuration) / 0.12);
      const pulseHighlight = step === 3 ? contact * returnFraction : 0;
      const pinHead = parts.pin.lastElementChild;
      pinHead.setAttribute('r', 12 + 4 * pulseHighlight);
      pinHead.setAttribute('stroke-width', 3 + 2 * pulseHighlight);
    },

    dispose() {
      parts = null;
      step = 1;
    },
  };
})());
