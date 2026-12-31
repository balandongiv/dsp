Scene.register('matching-overlay', (() => {
  let parts;
  let step;
  const clamp = value => Math.max(0, Math.min(1, value));
  function ease(value) {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  }

  function attr(key, name, value) {
    parts[key].setAttribute(name, value);
  }

  function move(key, x, y = 0) {
    attr(key, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(key, opacity) {
    attr(key, 'opacity', opacity);
  }

  return {
    setup(api) {
      parts = {};
      for (const key of 'first second head body arm hand patches patch0 patch1 bin chip0 chip1'.split(' ')) {
        parts[key] = api.slide.querySelector('#matching-overlay-' + key);
      }
      step = 1;
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      // The grip follows the sheet while the elbow stays near the shoulder.
      const phase = ease(elapsed / 2);
      const travel = 65 * (phase - 1);
      const offset = step === 3 ? 0 : travel;
      const breath = 2 * Math.sin(t * 1.7);
      move('body', 0, breath);
      move('head', 0, breath);
      move('hand', offset);
      const elbow = 385 + offset * 0.5;
      const shoulder = 315;
      const reach = offset * 0.34;
      const cuff = 386 + reach;
      const sleevePath = 'M' + shoulder + ' 474Q338 467 ' + (359 + reach) +
        ' 490L' + cuff + ' 518L' + (354 + reach) + ' 553L310 526';
      parts.arm.firstElementChild.setAttribute('d', sleevePath);
      parts.arm.children[1].setAttribute('d', 'M' + (347 + reach) + ' 544L' + (379 + reach) + ' 508');
      const wrist = 423 + offset;
      const forearm = 'M' + (361 + reach) + ' 544Q' + elbow + ' 569 ' + (elbow + 9) + ' 553L' +
        (wrist + 22) + ' 475L' + wrist + ' 461L' + (elbow - 3) + ' 513Z';
      parts.arm.lastElementChild.setAttribute('d', forearm);
      move('first', offset);
      move('second', offset);
      show('first', step === 2 ? 0 : 1);
      show('second', step === 2 ? 1 : 0);

      // Trace the registration of successive windows after the pass.
      
      const sheet = step === 2 ? parts.second : parts.first;
      const focus = 4 + 4 * Math.sin(t * 0.75);
      // The second sheet tests a wider pitch. The aperture edges carry
      // the registration marks, so the trim itself stays fixed throughout.
      const alignment = 1 - Math.abs(offset) / 65;
      const passing = step < 3 && elapsed < 2;
      const edge = passing ? alignment * 8 : focus;
      for (let i = 0; i < 9; i++) {
        const mark = sheet.children[i + 1];
        const pulse = Math.max(0, 1 - Math.abs(i - edge));
        mark.setAttribute('stroke-width', 4 + 3 * pulse);
        mark.setAttribute('stroke', pulse > 0.4 ? 'var(--sk-accent)' : 'var(--sk-navy)');
      }

      // Bring the samples together before releasing the corresponding chips.
      const tally = step >= 3;
      show('bin', tally ? 1 : 0);
      show('patches', tally ? 1 : 0);
      const join = ease(elapsed / 1.1);
      const fall = clamp((elapsed - 1.1) / 0.85);
      const merge = ease((elapsed - 1.95) / 0.55);
      const cancel = ease((elapsed - 2.5) / 0.28);
      for (let i = 0; i < 2; i++) {
        const side = i === 0 ? -1 : 1;
        const origin = i === 0 ? 1350 : 1450;
        const target = 1660 + side * 52;
        const x = origin + (target - origin) * join;
        const y = 455 + 125 * join;
        // Keep the patches above the mouth of the box after cancellation.
        const lift = 4 * Math.sin(t * 2.1 + i) * cancel;
        const near = ease((elapsed - 0.65) / 0.45);
        const separation = 8 * near * (1 - cancel);
        const shift = side * separation;
        move('patch' + i, x - shift, y + lift);
        const chip = 'chip' + i;
        const chipX = 1660 + side * 52 * (1 - merge);
        const chipY = 580 + 138 * fall * fall + 41 * merge;
        move(chip, chipX, chipY);
        show(chip, tally ? ease((elapsed - 1) / 0.15) * (1 - cancel) : 0);
      }
      // The two signed paths stay visible while the surviving stack settles.
      // Each remaining match travels separately down the positive channel.
      // Its horizontal motion begins only after reaching the sloped guide.
      const start = 2.7;
      const landing = 777;
      const entrance = 580;
      const guide = 730;
      const channel = 1606;
      for (let i = 0; i < 4; i++) {
        const token = parts.bin.children[10 + i * 2];
        const sign = parts.bin.children[11 + i * 2];
        const age = elapsed - start - i * 0.24;
        const drop = clamp(age / 0.7);
        const slide = ease((age - 0.7) / 0.4);
        const settle = ease(age / 0.12);
        const destination = 1573 + i * 54;
        const x = channel + (destination - channel) * slide;
        const y = entrance + (guide - entrance) * drop * drop + (landing - guide) * slide;
        const transform = 'translate(' + (x - destination) + ' ' + (y - landing) + ')';
        token.setAttribute('transform', transform);
        sign.setAttribute('transform', transform);
        token.setAttribute('opacity', settle);
        sign.setAttribute('opacity', settle);
      }
    },

    dispose() {
      parts = null;
    },
  };
})());
