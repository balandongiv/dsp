Scene.register('reuse-stencils', (() => {
  let parts, step;
  const set = (key, attr, value) => parts[key].setAttribute(attr, value);
  const move = (key, x, y, extra = '') => set(key, 'transform', 'translate(' + x + ' ' + y + ') ' + extra);
  const show = (key, value) => set(key, 'opacity', value);
  const ease = x => {
    const u = Math.min(1, Math.max(0, x));
    return u * u * (3 - 2 * u);
  };
  return {
    setup(api) {
      parts = {};
      for (const node of api.slide.querySelectorAll('[id^="reuse-stencils-"]')) {
        parts[node.id.slice('reuse-stencils-'.length)] = node;
      }
      step = 1;
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);

      // The roller enters at the left guide and leaves each motif on the sheet.
      const referenceLength = 1490;
      const referenceOrigin = 350;
      const markPitch = 178;
      const rollerRadius = 32;
      const shortPitch = 78;
      const feedStart = 352;
      const feedDistance = 229;
      const upperLane = 450;
      const laneSpacing = 135;
      const outputStart = 1195;
      const outputTop = 518;
      const outputSpacing = 122;
      const stampDuration = 1.2;
      const stampStart = 1;
      const copyStart = stampStart + stampDuration;
      const copyDuration = 1.4;
      const flipDuration = 0.8;
      const settleDuration = 1.3;
      // The full strip stays in place after the first pass. On a direct jump to
      // the combining step the pressed strips start at their right-hand stops.
      // Use elapsed time only for the current operation, keeping the printer's
      // posture and the slight return motion of the rollers on the slide clock.
      const ref = step === 1 ? ease(elapsed / 2.8) : 1;
      const travel = step === 2 ? ease(elapsed) : 1;
      const press = step === 2 ? Math.sin(Math.PI * ease((elapsed - stampStart) / stampDuration)) : 0;
      move('roller', referenceOrigin + referenceLength * ref, 0);
      move('wheel', 0, 304, 'rotate(' + (ref * referenceLength / rollerRadius * 180 / Math.PI + 5 * Math.sin(t)) + ')');
      for (let i = 0; i < 8; i++) {
        show('print' + i, ease((ref * referenceLength - 67 - markPitch * i) / 65));
      }
      show('work', step >= 2 ? 1 : 0);
      move('body', 0, 2 * Math.sin(t * 1.7));
      move('lever', 0, 0, 'rotate(' + (-8 * press) + ' 431 520)');
      move('arm', 0, 0, 'rotate(' + (13 * press) + ' 237 485)');
      for (let row = 0; row < 2; row++) {
        move('strip' + row, feedDistance * travel, 0);
        move('cutter' + row, 0, 9 * press);
        const angle = 540 * travel + 4 * Math.sin(t * 2 + row);
        move('drum' + row, 484, upperLane + row * laneSpacing, 'rotate(' + angle + ')');
        for (let j = 0; j < 4; j++) {
          show('slot' + row + j, step === 3 ? 1 : 0.48 + 0.52 * ease((elapsed - 1.5) / 0.4));
        }
      }
      // Both cutters share a pressure stroke. The printer's hand closes on the grip.
      const pressure = Math.max(0, press);
      const gripTravel = pressure * 8;
      const wristAngle = pressure * 3;
      const wrist = parts.arm.lastElementChild;
      wrist.setAttribute('transform', 'rotate(' + wristAngle + ' 413 515)');
      const leverShadow = parts.lever.firstElementChild;
      leverShadow.setAttribute('stroke-width', 19 - gripTravel * 0.1);
      // The two output trays accept separate copies of the same four-slot pieces.
      // The odd motif turns only on the lower track before the final alignment.
      const fan = step === 3 ? 1 : ease((elapsed - copyStart) / copyDuration);
      const join = step === 3 ? ease((elapsed - flipDuration) / settleDuration) : 0;
      show('outputs', step >= 2 ? ease((elapsed - 2) / 0.3) : 0);
      for (let row = 0; row < 2; row++) {
        for (let i = 0; i < 8; i++) {
          const odd = i % 2;
          const x = feedStart + feedDistance + shortPitch * Math.floor(i / 2);
          const y = upperLane + odd * laneSpacing;
          const flip = row && odd && step === 3 ? Math.cos(Math.PI * ease(elapsed / flipDuration)) : 1;
          const target = outputStart + i * shortPitch - (1 - join) * 26;
          const key = 'copy' + row + i;
          // Each registration mark stays fixed while the copies diverge.
          const route = Math.sin(Math.PI * fan);
          const clearance = (row === 0 ? -1 : 1) * 23 * route;
          const destinationY = outputTop + row * outputSpacing;
          const horizontal = x + fan * (target - x);
          const vertical = y + fan * (destinationY - y) + clearance;
          const alignment = step === 3 ? join : 0;
          const contact = ease((alignment - 0.6) / 0.4);
          const guide = 'register' + row + i;
          const ink = odd && row && step === 3 ? ease(elapsed / flipDuration) : 0;
          const visible = fan > 0 && step >= 2;
          const plate = parts[key].firstElementChild;
          const edgeColor = ink > 0.5 ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
          plate.setAttribute('stroke', edgeColor);
          show(guide, 0.5 + 0.5 * contact);
          show(key, visible ? fan : 0);
          move(key, horizontal, vertical, 'scale(1 ' + flip + ')');
        }
      }

    },
    dispose() {
      parts = null;
    },
  };
})());
