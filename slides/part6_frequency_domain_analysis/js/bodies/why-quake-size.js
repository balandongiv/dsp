
Scene.register('why-quake-size', (() => {
  let parts, step, started, prior;
  const clamp = v => Math.max(0, Math.min(1, v));
  const ease = v => v * v * (3 - 2 * v);
  const set = (key, name, value) => parts[key].setAttribute(name, value);
  const move = (key, x, y) => set(key, 'transform', 'translate(' + x + ' ' + y + ')');
  const turn = (key, angle, x, y) => set(key, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  const slow = phase => Math.sin(phase * 0.034);
  const fast = phase => Math.sin(phase * 0.105);
  const sum = phase => 22 * slow(phase) + 12 * fast(phase);
  
  function ground(t, phase) {
    const displacement = sum(phase) / 4;
    move('surface', displacement, 0);
    move('pit', displacement, 0);
    turn('house', displacement * 0.11, 285, 713);
    turn('crown0', Math.sin(t * 3.1) * 3, 6, -145);
    turn('crown1', Math.sin(t * 3.3 + 1) * 4, 6, -145);
    for (let i = 0; i < 4; i++) {
      const travel = (t * 280 + i * 100) % 400;
      const x = 160 + travel;
      const y = 3 * Math.sin(t * 5 + i);
      move('groundWave' + i, x, y);
      set('groundWave' + i, 'opacity', clamp(travel / 40) * clamp((400 - travel) / 40));
    }
    return displacement;
  }

  function instrument(dx, phase) {
    // The suspended mass hardly moves compared with the frame and drum.
    const mass = dx * 0.1;
    move('instrument', dx, 0);
    move('mass', mass - dx, 0);
    const top = 1066;
    const bottom = top + mass - dx;
    const span = bottom - top;
    let coil = 'M1066 366';
    for (let i = 1; i <= 14; i++) {
      const centre = top + span * i / 15;
      const x = centre + (i % 2 ? -23 : 23);
      coil += 'L' + x + ' ' + (366 + i * 7.6);
    }
    set('coil', 'd', coil + 'L' + bottom + ' 480');
    const penOffset = sum(phase);
    const angle = Math.atan2(penOffset, 93) * 180 / Math.PI;
    // Rotate the stylus about its pivot, then resolve the exact position of its tip.
    const radians = angle * Math.PI / 180 * 0.56;
    const horizontal = 93;
    const vertical = -126;
    const tipX = 1104 + horizontal * Math.cos(radians) - vertical * Math.sin(radians);
    const tipY = 554 + horizontal * Math.sin(radians) + vertical * Math.cos(radians);
    turn('pen', angle * 0.56, 1104, 554);
    return {x: tipX + dx, y: tipY};
  }

  function track(index, phase, position, fraction, progress) {
    const isRecord = index === 0;
    const origin = isRecord ? position.x : 1350;
    const centre = [428, 548, 642][index];
    const limit = Math.min(1920, origin + fraction * 760);
    const path = [];
    for (let x = origin; x <= limit; x += 4) {
      const offset = phase + x - position.x;
      const combined = sum(offset);
      const isolated = index === 1 ? 22 * slow(offset) : 12 * fast(offset);
      const output = isRecord ? combined : combined * (1 - progress) + isolated * progress;
      const correction = position.y - 428 - sum(phase);
      const blend = isRecord ? clamp(1 - (x - origin) / 44) : 0;
      const y = centre + output + correction * blend;
      path.push((path.length ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1));
    }
    set('wave' + index, 'd', path.join(' '));
  }

  function separate(elapsed) {
    const fraction = step < 2 ? 0 : step > 2 || prior > 2 ? 1 : ease(clamp(elapsed / 1.1));
    for (let i = 1; i <= 2; i++) {
      const gap = i === 1 ? 120 : 214;
      move('track' + i, 0, gap * (fraction - 1));
      set('track' + i, 'opacity', fraction);
    }
    return fraction;
  }

  function spectrum(elapsed) {
    const progress = step < 3 ? 0 : clamp(elapsed / 1.2);
    set('scale', 'opacity', clamp(progress * 5));
    for (let i = 0; i < 2; i++) {
      
      const size = i === 0 ? 1 : 12 / 22;
      const lift = ease(clamp(progress * 1.4 - i * 0.3));
      const pulse = 1;
      const height = lift * size;
      const transform = 'translate(0 800) scale(1 ' + height + ') translate(0 -800)';
      set('bar' + i, 'transform', transform);
    }
  }

  return {
    setup(api) {
      parts = {};
      for (const element of api.slide.querySelectorAll('[id^="why-quake-size-"]')) {
        parts[element.id.slice('why-quake-size-'.length)] = element;
      }
      step = 1;
      prior = 1;
      started = 0;
    },
    step(n, api) {
      prior = step;
      step = n;
      started = api.stepStarted;
    },
    draw(api, t) {
      // The stored trace moves to the left while the two components retain their relative phase.
      const phase = t * 124;
      const elapsed = t - started;
      const displacement = ground(t, phase);
      const position = instrument(displacement, phase);
      const progress = separate(elapsed);
      const fraction = step === 1 ? clamp(t / 2.5) : 1;
      // Highlight the rotating drum's passing grid lines behind the stylus.
      const stripes = parts.drum.querySelectorAll('path');
      const shift = (phase % 17) - 8.5;
      for (const stripe of stripes) {
        stripe.setAttribute('transform', 'translate(' + shift + ' 0)');
      }
      for (let index = 0; index < 3; index++) {
        track(index, phase, position, fraction, progress);
      }
      spectrum(elapsed);
    },
    dispose() {
      parts = null;
    }
  };
})());
