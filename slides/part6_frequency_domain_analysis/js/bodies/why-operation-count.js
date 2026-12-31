Scene.register('why-operation-count', (() => {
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
      for (const node of api.slide.querySelectorAll('[id^="why-operation-count-"]')) {
        parts[node.id.slice('why-operation-count-'.length)] = node;
      }
      step = 1;
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);

      // Both heights use the same scale. The number of visible courses
      // describes construction, while the top edge carries the actual ratio.
      const directCount = 1048576;
      const fftCount = 20480;
      const ground = 840;
      const fullHeight = 482;
      const shortHeight = fullHeight * fftCount / directCount;
      const base = 358;
      const courseHeight = 30;
      const courseCount = 16;
      const progress = step === 1 ? 0.012 * ease(elapsed / 1.4)
        : step === 2 ? 0.012 + 0.988 * ease(elapsed / 5.2) : 1;
      const shortProgress = Math.min(1, progress * directCount / fftCount);
      const height = progress * fullHeight;
      const top = ground - height;
      const currentShort = shortHeight * shortProgress;
      const settle = step === 3 ? 1 - ease(elapsed / 0.65) : 0;
      move('bricks', 0, -2 * settle * Math.sin(elapsed * 15));

      // The input is a real 32 by 32 array. The sweep marks successive columns
      // on the shared list before the two supplies of work separate.
      const sampling = t % 3.2 / 3.2;
      const column = sampling * 31;
      move('feed', 11 * column, 0);
      for (let row = 0; row < 32; row++) {
        const phase = (sampling + row / 32) % 1;
        const highlight = 0.65 + 0.35 * Math.sin(phase * Math.PI);
        show('line' + row, highlight);
      }

      // Each course is anchored at its bottom, allowing an in-progress course
      // to grow continuously without stretching the finished stack.
      for (let row = 0; row < courseCount; row++) {
        const key = 'course' + row;
        const bottom = ground - row * courseHeight;
        const visible = Math.min(1, Math.max(0, (height - row * courseHeight) / courseHeight));
        const transform = 'translate(0 ' + bottom + ') scale(1 ' + visible + ') translate(0 ' + (-bottom) + ')';
        set(key, 'transform', transform);
        show(key, visible > 0 ? 1 : 0);
      }
      const cap = parts.tower.firstElementChild;
      cap.setAttribute('y', top);
      cap.setAttribute('height', height);
      const small = parts.short.firstElementChild;
      small.setAttribute('y', ground - currentShort);
      small.setAttribute('height', currentShort);
      show('short', shortProgress > 0 ? 1 : 0);

      // The trolley moves along the girder. The winding drum and the cable
      // share one hook position, keeping the suspended brick attached.
      const cycle = t % 2.6 / 2.6;
      const out = ease(cycle / 0.34);
      const back = ease((cycle - 0.69) / 0.31);
      const cross = out - back;
      const trolleyX = progress === 1 ? 1844 + 18 * Math.sin(t * 1.6) : 1844 - cross * 187;
      const hanging = Math.max(337, top - 65);
      const clearance = Math.min(715, hanging + 95);
      const lift = ease(cycle / 0.28);
      const lower = ease((cycle - 0.4) / 0.28);
      const hookY = progress === 1 ? 337 + 2 * Math.sin(t * 3) : clearance - (clearance - hanging) * (lift - lower);
      const sway = 3 * Math.sin(t * 4.3);
      const cableLength = Math.max(1, hookY - 319);
      move('trolley', trolleyX, 0);
      move('spool', 0, 302, 'rotate(' + (hookY * 4) + ')');
      move('hook', trolleyX + sway, hookY);
      const rope = parts.cable.firstElementChild;
      const x1 = trolleyX - 12;
      const x2 = trolleyX + 12;
      const endY = 319 + cableLength;
      const strand1 = 'M' + x1 + ' 319L' + (x1 + sway) + ' ' + endY;
      const strand2 = 'M' + x2 + ' 319L' + (x2 + sway) + ' ' + endY;
      rope.setAttribute('d', strand1 + strand2);
      const carrying = cycle < 0.68 && progress < 1;
      move('load', trolleyX + sway, hookY + 35);
      show('load', carrying ? 1 : 0);
      const firstDrop = shortProgress;
      move('fftload', 1185, 765 + 51 * firstDrop);
      show('fftload', firstDrop < 1 ? 1 : 0);

      // Counts on the plates follow the two cumulative totals. They stop at
      // their own bounds, independently of the operator's continuing motion.
      const values = parts.numbers.querySelectorAll('text');
      const format = number => Math.round(number).toLocaleString('en-US');
      values[1].textContent = format(progress * directCount);
      values[3].textContent = format(shortProgress * fftCount);
      const guide = step === 3 ? ease(elapsed / 2.2) : 0;
      move('marker', 1240 + guide * 280, 0);
      show('marker', step === 3 ? 1 : 0);

      // The worker lifts the cup to the lips and lowers it with a short pause.
      // The rising steam and breathing have their own independent rhythms.
      const sip = 0.5 - 0.5 * Math.cos(t * 1.15);
      const breath = 2 * Math.sin(t * 1.8);
      move('torso', 0, breath);
      move('head', 0, 0, 'rotate(' + (-4 * sip) + ' 945 605)');
      move('drink', -12 * sip, -13 * sip, 'rotate(' + (-17 * sip) + ' 985 638)');
      move('cup', -23 * sip, 0, 'rotate(' + (12 * sip) + ' 1090 623)');
      for (let i = 0; i < 2; i++) {
        const phase = (t / 2.1 + i * 0.42) % 1;
        move('steam' + i, 3 * Math.sin(phase * 6.28), -17 * phase);
        show('steam' + i, Math.sin(phase * Math.PI));
      }

    },
    dispose() {
      parts = null;
    },
  };
})());
